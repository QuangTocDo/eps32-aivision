#include "face_recognizer.h"

#include <algorithm>
#include <cmath>
#include <stdio.h>
#include <string.h>
#include <string>
#include <utility>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "sdkconfig.h"

#include "dl_feat_base.hpp"
#include "dl_feat_image_preprocessor.hpp"
#include "dl_feat_postprocessor.hpp"
#include "dl_model_base.hpp"

#include "human_face_feat_mfn_model.h"

static const char *TAG = "face_recognizer";

namespace {
constexpr const char *kDbPath = "/spiffs/faces_v1.bin";
constexpr const char *kDbTmpPath = "/spiffs/faces_v1.tmp";
constexpr char kDbMagic[4] = {'F', 'D', 'B', '1'};
constexpr uint16_t kDbVersion = 1;
constexpr int kMaxSamplesPerPerson = 5;
constexpr int kMaxTotalSamples = 150;
constexpr float kDefaultSimThr = 0.55f;

#pragma pack(push, 1)
struct FaceDbHeader {
  char magic[4];
  uint16_t version;
  uint16_t feat_len;
  uint16_t count;
  uint16_t reserved;
};
#pragma pack(pop)

struct FaceDbEntry {
  char name[32] = {0};
  std::vector<float> feat;
};

class MFNStage : public dl::feat::FeatImpl {
public:
  explicit MFNStage(const uint8_t *model_data) {
    m_model = new dl::Model(reinterpret_cast<const char *>(model_data), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    m_model->minimize();
    m_image_preprocessor =
      new dl::image::FeatImagePreprocessor(m_model, {127.5f, 127.5f, 127.5f}, {127.5f, 127.5f, 127.5f}, true);
    m_postprocessor = new dl::feat::FeatPostprocessor(m_model);
  }
};

struct FaceRecognizerState {
  MFNStage *mfn = nullptr;
  SemaphoreHandle_t model_lock = nullptr;
  SemaphoreHandle_t db_lock = nullptr;
  float sim_thr = kDefaultSimThr;
  int feat_len = 0;
  std::vector<FaceDbEntry> entries;
};

FaceRecognizerState g_rec;

bool sanitize_name(const char *raw, char *out, size_t out_size) {
  if (!raw || !out || out_size < 2) {
    return false;
  }
  const char *start = raw;
  while (*start == ' ' || *start == '\t') {
    ++start;
  }
  size_t raw_len = strlen(start);
  while (raw_len > 0 && (start[raw_len - 1] == ' ' || start[raw_len - 1] == '\t')) {
    --raw_len;
  }
  if (raw_len == 0) {
    return false;
  }
  size_t w = 0;
  for (size_t i = 0; i < raw_len && w + 1 < out_size; ++i) {
    unsigned char ch = static_cast<unsigned char>(start[i]);
    if (ch < 0x20 || ch == 0x7f || ch == '"' || ch == '\\') {
      continue;
    }
    out[w++] = static_cast<char>(ch);
  }
  while (w > 0 && (out[w - 1] == ' ' || out[w - 1] == '\t')) {
    --w;
  }
  out[w] = '\0';
  return w > 0;
}

float cosine_similarity(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) {
    return 0.0f;
  }
  float dot = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
  }
  return dot;
}

bool save_db_locked() {
  if (g_rec.feat_len <= 0) {
    return false;
  }
  FILE *f = fopen(kDbTmpPath, "wb");
  if (!f) {
    ESP_LOGE(TAG, "Failed to open %s for writing", kDbTmpPath);
    return false;
  }

  FaceDbHeader hdr{};
  memcpy(hdr.magic, kDbMagic, sizeof(kDbMagic));
  hdr.version = kDbVersion;
  hdr.feat_len = static_cast<uint16_t>(g_rec.feat_len);
  hdr.count = static_cast<uint16_t>(g_rec.entries.size());
  hdr.reserved = 0;

  bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1;
  for (size_t i = 0; ok && i < g_rec.entries.size(); ++i) {
    const FaceDbEntry &e = g_rec.entries[i];
    if (e.feat.size() != static_cast<size_t>(g_rec.feat_len)) {
      ok = false;
      break;
    }
    if (fwrite(e.name, sizeof(e.name), 1, f) != 1 ||
        fwrite(e.feat.data(), sizeof(float), static_cast<size_t>(g_rec.feat_len), f) !=
          static_cast<size_t>(g_rec.feat_len)) {
      ok = false;
      break;
    }
  }
  if (fflush(f) != 0) {
    ok = false;
  }
  if (fclose(f) != 0) {
    ok = false;
  }
  if (!ok) {
    remove(kDbTmpPath);
    return false;
  }
  remove(kDbPath);
  if (rename(kDbTmpPath, kDbPath) != 0) {
    ESP_LOGE(TAG, "Failed to rename %s -> %s", kDbTmpPath, kDbPath);
    remove(kDbTmpPath);
    return false;
  }
  return true;
}

void load_db_locked() {
  g_rec.entries.clear();
  FILE *f = fopen(kDbPath, "rb");
  if (!f) {
    ESP_LOGI(TAG, "No existing face DB at %s (starting empty)", kDbPath);
    return;
  }
  FaceDbHeader hdr{};
  if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, kDbMagic, sizeof(kDbMagic)) != 0 ||
      hdr.version != kDbVersion || hdr.feat_len != static_cast<uint16_t>(g_rec.feat_len) ||
      hdr.count > kMaxTotalSamples) {
    ESP_LOGW(TAG, "Face DB header mismatch or corrupt; ignoring %s", kDbPath);
    fclose(f);
    return;
  }

  for (uint16_t i = 0; i < hdr.count; ++i) {
    FaceDbEntry e;
    e.feat.resize(hdr.feat_len);
    if (fread(e.name, sizeof(e.name), 1, f) != 1 ||
        fread(e.feat.data(), sizeof(float), hdr.feat_len, f) != hdr.feat_len) {
      ESP_LOGW(TAG, "Truncated face DB at entry %u", static_cast<unsigned>(i));
      break;
    }
    e.name[sizeof(e.name) - 1] = '\0';
    g_rec.entries.push_back(std::move(e));
  }
  fclose(f);
  ESP_LOGI(TAG, "Loaded %u face samples (feat_len=%d) from %s",
           static_cast<unsigned>(g_rec.entries.size()), g_rec.feat_len, kDbPath);
}

}  // namespace

bool face_recognizer_init() {
  if (g_rec.mfn && g_rec.model_lock && g_rec.db_lock) {
    return true;
  }
  if (!g_rec.model_lock) {
    g_rec.model_lock = xSemaphoreCreateMutex();
  }
  if (!g_rec.db_lock) {
    g_rec.db_lock = xSemaphoreCreateMutex();
  }
  if (!g_rec.model_lock || !g_rec.db_lock) {
    ESP_LOGE(TAG, "Failed to create face recognizer mutexes");
    return false;
  }
  if (xSemaphoreTake(g_rec.model_lock, portMAX_DELAY) != pdTRUE) {
    return false;
  }
  if (!g_rec.mfn) {
#if CONFIG_SPIRAM_USE_MALLOC
#ifdef CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL
    constexpr size_t kDefaultExtmemLimit = CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL;
#else
    constexpr size_t kDefaultExtmemLimit = 4096;
#endif
    heap_caps_malloc_extmem_enable(0);
#endif
    g_rec.mfn = new MFNStage(human_face_feat_mfn_espdl);
#if CONFIG_SPIRAM_USE_MALLOC
    heap_caps_malloc_extmem_enable(kDefaultExtmemLimit);
#endif
    if (g_rec.mfn) {
      g_rec.feat_len = g_rec.mfn->get_feat_len();
    }
  }
  xSemaphoreGive(g_rec.model_lock);

  if (!g_rec.mfn || g_rec.feat_len <= 0) {
    ESP_LOGE(TAG, "Failed to initialize MFN_S8_V1 model");
    return false;
  }

  if (xSemaphoreTake(g_rec.db_lock, portMAX_DELAY) == pdTRUE) {
#if CONFIG_SPIRAM_USE_MALLOC
#ifdef CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL
    constexpr size_t kDefaultExtmemLimit = CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL;
#else
    constexpr size_t kDefaultExtmemLimit = 4096;
#endif
    heap_caps_malloc_extmem_enable(0);
#endif
    load_db_locked();
#if CONFIG_SPIRAM_USE_MALLOC
    heap_caps_malloc_extmem_enable(kDefaultExtmemLimit);
#endif
    xSemaphoreGive(g_rec.db_lock);
  }
  ESP_LOGI(TAG, "MFN_S8_V1 face recognizer initialized (feat_len=%d, thr=%.2f)", g_rec.feat_len, g_rec.sim_thr);
  return true;
}

void face_recognizer_set_threshold(float thr) {
  float clamped = std::max(0.35f, std::min(0.85f, thr));
  g_rec.sim_thr = clamped;
}

int face_recognizer_get_threshold_pct() {
  return static_cast<int>(g_rec.sim_thr * 100.0f + 0.5f);
}

int face_recognizer_get_sample_count() {
  if (!g_rec.db_lock) {
    return 0;
  }
  int count = 0;
  if (xSemaphoreTake(g_rec.db_lock, pdMS_TO_TICKS(100)) == pdTRUE) {
    count = static_cast<int>(g_rec.entries.size());
    xSemaphoreGive(g_rec.db_lock);
  }
  return count;
}

bool face_recognizer_extract(const dl::image::img_t &img,
                             const std::vector<int> &landmarks,
                             std::vector<float> &out_feat) {
  if (!img.data || img.width == 0 || img.height == 0 || landmarks.size() != 10) {
    return false;
  }
  if (!face_recognizer_init()) {
    return false;
  }
  if (xSemaphoreTake(g_rec.model_lock, portMAX_DELAY) != pdTRUE) {
    return false;
  }
  dl::TensorBase *feat_tensor = g_rec.mfn->run(img, landmarks);
  bool ok = false;
  if (feat_tensor && feat_tensor->data && feat_tensor->get_size() > 0) {
    int n = feat_tensor->get_size();
    const float *ptr = static_cast<const float *>(feat_tensor->data);
    out_feat.assign(ptr, ptr + n);
    float norm_sq = 0.0f;
    bool valid = true;
    for (int i = 0; i < n; ++i) {
      if (std::isnan(out_feat[i]) || std::isinf(out_feat[i])) {
        valid = false;
        break;
      }
      norm_sq += out_feat[i] * out_feat[i];
    }
    if (valid && norm_sq > 1e-6f) {
      float inv_norm = 1.0f / std::sqrt(norm_sq);
      for (int i = 0; i < n; ++i) {
        out_feat[i] *= inv_norm;
      }
      ok = true;
    }
  }
  xSemaphoreGive(g_rec.model_lock);
  return ok;
}

FaceRecMatch face_recognizer_identify(const dl::image::img_t &img, const std::vector<int> &landmarks) {
  FaceRecMatch match;
  std::vector<float> query_feat;
  if (!face_recognizer_extract(img, landmarks, query_feat)) {
    return match;
  }
  if (!g_rec.db_lock || xSemaphoreTake(g_rec.db_lock, pdMS_TO_TICKS(200)) != pdTRUE) {
    return match;
  }
  float best_sim = -1.0f;
  int best_idx = -1;
  for (size_t i = 0; i < g_rec.entries.size(); ++i) {
    float sim = cosine_similarity(query_feat, g_rec.entries[i].feat);
    if (sim > best_sim) {
      best_sim = sim;
      best_idx = static_cast<int>(i);
    }
  }
  if (best_idx >= 0) {
    match.similarity = best_sim;
    if (best_sim >= g_rec.sim_thr) {
      match.matched = true;
      strncpy(match.name, g_rec.entries[best_idx].name, sizeof(match.name) - 1);
      match.name[sizeof(match.name) - 1] = '\0';
    }
  }
  xSemaphoreGive(g_rec.db_lock);
  return match;
}

int face_recognizer_enroll(const dl::image::img_t &img,
                           const std::vector<int> &landmarks,
                           const char *raw_name,
                           char *err_buf,
                           size_t err_buf_size,
                           int *out_person_samples) {
  auto set_err = [&](const char *msg) {
    if (err_buf && err_buf_size > 0) {
      snprintf(err_buf, err_buf_size, "%s", msg);
    }
  };

  char clean_name[32] = {0};
  if (!sanitize_name(raw_name, clean_name, sizeof(clean_name))) {
    set_err("invalid_name");
    return 0;
  }
  if (!face_recognizer_init()) {
    set_err("init_failed");
    return 0;
  }

  std::vector<float> feat;
  if (!face_recognizer_extract(img, landmarks, feat)) {
    set_err("extract_failed");
    return 0;
  }

  if (xSemaphoreTake(g_rec.db_lock, portMAX_DELAY) != pdTRUE) {
    set_err("db_busy");
    return 0;
  }

  if (static_cast<int>(g_rec.entries.size()) >= kMaxTotalSamples) {
    xSemaphoreGive(g_rec.db_lock);
    set_err("db_full");
    return 0;
  }

  int person_count = 0;
  for (const auto &e : g_rec.entries) {
    if (strcmp(e.name, clean_name) == 0) {
      ++person_count;
    }
  }
  if (person_count >= kMaxSamplesPerPerson) {
    xSemaphoreGive(g_rec.db_lock);
    set_err("person_limit_reached");
    return 0;
  }

  FaceDbEntry entry;
  strncpy(entry.name, clean_name, sizeof(entry.name) - 1);
  entry.feat = std::move(feat);
  g_rec.entries.push_back(std::move(entry));

  if (!save_db_locked()) {
    g_rec.entries.pop_back();
    xSemaphoreGive(g_rec.db_lock);
    set_err("storage_error");
    return 0;
  }

  int updated_count = person_count + 1;
  if (out_person_samples) {
    *out_person_samples = updated_count;
  }
  xSemaphoreGive(g_rec.db_lock);
  return updated_count;
}

int face_recognizer_delete_person(const char *raw_name) {
  char clean_name[32] = {0};
  if (!sanitize_name(raw_name, clean_name, sizeof(clean_name)) || !g_rec.db_lock) {
    return 0;
  }
  if (xSemaphoreTake(g_rec.db_lock, portMAX_DELAY) != pdTRUE) {
    return 0;
  }
  size_t before = g_rec.entries.size();
  g_rec.entries.erase(
    std::remove_if(g_rec.entries.begin(), g_rec.entries.end(), [&](const FaceDbEntry &e) {
      return strcmp(e.name, clean_name) == 0;
    }),
    g_rec.entries.end()
  );
  int deleted = static_cast<int>(before - g_rec.entries.size());
  if (deleted > 0) {
    save_db_locked();
  }
  xSemaphoreGive(g_rec.db_lock);
  return deleted;
}

bool face_recognizer_clear_all() {
  if (!g_rec.db_lock || xSemaphoreTake(g_rec.db_lock, portMAX_DELAY) != pdTRUE) {
    return false;
  }
  g_rec.entries.clear();
  remove(kDbTmpPath);
  remove(kDbPath);
  xSemaphoreGive(g_rec.db_lock);
  return true;
}

int face_recognizer_get_list_json(char *buf, size_t buf_size) {
  if (!buf || buf_size == 0) {
    return 0;
  }
  if (!g_rec.db_lock || xSemaphoreTake(g_rec.db_lock, pdMS_TO_TICKS(300)) != pdTRUE) {
    return snprintf(buf, buf_size, "{\"error\":\"busy\",\"persons\":[]}");
  }

  std::vector<std::pair<std::string, int>> grouped;
  for (const auto &e : g_rec.entries) {
    bool found = false;
    for (auto &g : grouped) {
      if (g.first == e.name) {
        ++g.second;
        found = true;
        break;
      }
    }
    if (!found) {
      grouped.emplace_back(e.name, 1);
    }
  }

  int n = snprintf(
    buf,
    buf_size,
    "{\"threshold_pct\":%d,\"total_samples\":%u,\"max_samples_per_person\":%d,\"max_total_samples\":%d,\"persons\":[",
    face_recognizer_get_threshold_pct(),
    static_cast<unsigned>(g_rec.entries.size()),
    kMaxSamplesPerPerson,
    kMaxTotalSamples
  );

  for (size_t i = 0; i < grouped.size() && n > 0 && static_cast<size_t>(n) < buf_size; ++i) {
    n += snprintf(
      buf + n,
      buf_size - n,
      "%s{\"name\":\"%s\",\"samples\":%d}",
      (i > 0 ? "," : ""),
      grouped[i].first.c_str(),
      grouped[i].second
    );
  }

  if (n > 0 && static_cast<size_t>(n) < buf_size) {
    n += snprintf(buf + n, buf_size - n, "]}");
  } else {
    buf[buf_size - 1] = '\0';
  }

  xSemaphoreGive(g_rec.db_lock);
  return n;
}

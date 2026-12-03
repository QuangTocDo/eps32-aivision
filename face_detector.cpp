#include "face_detector.h"
#include "face_recognizer.h"
#include "telegram_notify.h"

#include <Arduino.h>
#include <algorithm>
#include <list>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include "dl_detect_base.hpp"
#include "dl_detect_espdet_postprocessor.hpp"
#include "dl_detect_mnp_postprocessor.hpp"
#include "dl_image_draw.hpp"
#include "dl_image_jpeg.hpp"
#include "dl_image_preprocessor.hpp"
#include "dl_model_base.hpp"

#include "espdet_pico_224_224_face_model.h"
#include "human_face_detect_mnp_model.h"

static const char *TAG = "face_detector";

namespace {
constexpr int kModelInputSize = 224;
constexpr float kDefaultScoreThr = 0.35f;
constexpr float kDefaultNmsThr = 0.70f;
constexpr float kMnpLandmarkThr = 0.25f;
constexpr float kMnpNmsThr = 0.50f;
constexpr int kMinEnrollFacePx = 36;
constexpr size_t kMaxEventLog = 16;
// Bộ nhớ RAM trong (SRAM) dành cho tensor trung gian của ESPDet. 0 = toàn bộ nằm trong PSRAM (chậm).
// Tăng lên (vd 48 * 1024) nếu det_ms vẫn cao và heap trong còn dư; hạ về 0 nếu WiFi/HTTP bị treo.
constexpr int kEspdetInternalBytes = 32 * 1024;

class ESPDetStage : public dl::detect::DetectImpl {
public:
  ESPDetStage(const uint8_t *model_data, float score_thr, float nms_thr) {
    m_model = new dl::Model(
      reinterpret_cast<const char *>(model_data), fbs::MODEL_LOCATION_IN_FLASH_RODATA, kEspdetInternalBytes
    );
    m_model->minimize();
    m_image_preprocessor = new dl::image::ImagePreprocessor(m_model, {0, 0, 0}, {255, 255, 255});
    m_image_preprocessor->enable_letterbox({114, 114, 114});
    m_postprocessor = new dl::detect::ESPDetPostProcessor(
      m_model, m_image_preprocessor, score_thr, nms_thr, 10, {{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}}
    );
  }
};

class MNPStage {
public:
  MNPStage(const uint8_t *model_data, float score_thr, float nms_thr) {
    m_model = new dl::Model(reinterpret_cast<const char *>(model_data), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    m_model->minimize();
    m_image_preprocessor = new dl::image::ImagePreprocessor(m_model, {0, 0, 0}, {1, 1, 1}, true);
    m_postprocessor = new dl::detect::MNPPostprocessor(
      m_model, m_image_preprocessor, score_thr, nms_thr, 10, {{1, 1, 0, 0, {{48, 48}}}}
    );
  }

  ~MNPStage() {
    delete m_postprocessor;
    delete m_image_preprocessor;
    delete m_model;
  }

  void attach_landmarks(const dl::image::img_t &img, std::list<dl::detect::result_t> &faces) {
    for (auto &face : faces) {
      if (face.box.size() < 4) {
        continue;
      }
      int center_x = (face.box[0] + face.box[2]) >> 1;
      int center_y = (face.box[1] + face.box[3]) >> 1;
      int side = DL_MAX(face.box[2] - face.box[0], face.box[3] - face.box[1]);
      if (side < 8) {
        continue;
      }
      int x1 = DL_CLIP(center_x - (side >> 1), 0, img.width - 1);
      int y1 = DL_CLIP(center_y - (side >> 1), 0, img.height - 1);
      int x2 = DL_CLIP(x1 + side, 0, img.width - 1);
      int y2 = DL_CLIP(y1 + side, 0, img.height - 1);
      if (x2 <= x1 || y2 <= y1) {
        continue;
      }
      std::vector<int> crop_box = {x1, y1, x2, y2};

      m_postprocessor->clear_result();
      m_image_preprocessor->preprocess(img, crop_box);
      m_model->run();
      m_postprocessor->postprocess();
      m_postprocessor->nms();

      std::list<dl::detect::result_t> &res = m_postprocessor->get_result(img.width, img.height);
      if (!res.empty() && res.front().keypoint.size() == 10) {
        face.keypoint = res.front().keypoint;
        face.limit_keypoint(img.width, img.height);
      }
    }
  }

  bool track_face(const dl::image::img_t &img, const int prev_box[4], dl::detect::result_t &out) {
    int bw_prev = prev_box[2] - prev_box[0];
    int bh_prev = prev_box[3] - prev_box[1];
    int side = DL_MAX(bw_prev, bh_prev);
    if (side < 8) {
      return false;
    }
    int cx = (prev_box[0] + prev_box[2]) >> 1;
    int cy = (prev_box[1] + prev_box[3]) >> 1;
    int search_side = (side * 18) / 10;
    int half = search_side >> 1;
    int x1 = DL_CLIP(cx - half, 0, img.width - 1);
    int y1 = DL_CLIP(cy - half, 0, img.height - 1);
    int x2 = DL_CLIP(x1 + search_side, 0, img.width - 1);
    int y2 = DL_CLIP(y1 + search_side, 0, img.height - 1);
    if (x2 <= x1 || y2 <= y1) {
      return false;
    }
    std::vector<int> crop_box = {x1, y1, x2, y2};

    m_postprocessor->clear_result();
    m_image_preprocessor->preprocess(img, crop_box);
    m_model->run();
    m_postprocessor->postprocess();
    m_postprocessor->nms();

    std::list<dl::detect::result_t> &res = m_postprocessor->get_result(img.width, img.height);
    if (res.empty() || res.front().box.size() != 4 || res.front().keypoint.size() != 10) {
      return false;
    }
    dl::detect::result_t cand = res.front();
    cand.limit_box(img.width, img.height);
    cand.limit_keypoint(img.width, img.height);
    int bw = cand.box[2] - cand.box[0];
    int bh = cand.box[3] - cand.box[1];
    if (bw < 14 || bh < 14) {
      return false;
    }
    out = std::move(cand);
    return true;
  }

private:
  dl::Model *m_model = nullptr;
  dl::image::ImagePreprocessor *m_image_preprocessor = nullptr;
  dl::detect::MNPPostprocessor *m_postprocessor = nullptr;
};

struct FaceRecord {
  float score = 0.0f;
  std::vector<int> box;
  std::vector<int> keypoint;
  char status[16] = "det_only";
  char name[32] = {0};
  float sim = 0.0f;
  bool confirmed = false;
};

struct FaceEventRecord {
  uint32_t seq = 0;
  int64_t ts_ms = 0;
  char status[16] = {0};
  char name[32] = {0};
  float sim = 0.0f;
  float det_score = 0.0f;
  int64_t latency_ms = 0;
  int box[4] = {0, 0, 0, 0};
};

// Nhớ người đã nhận diện ở frame trước để bám nhanh bằng MNP (8 ms) và không chạy lại MFN liên tục.
struct Track {
  int box[4] = {0, 0, 0, 0};
  char name[32] = {0};
  float sim = 0.0f;
  bool matched = false;
  int unknown_attempts = 0;
  int64_t first_seen_ms = 0;
  int64_t last_seen_ms = 0;
  int64_t rec_ms = 0;  // thời điểm MFN thật sự chạy lần cuối cho khuôn mặt này
};
constexpr int kMaxTracks = 4;
constexpr int64_t kTrackLostGraceMs = 700;       // giữ phiên bám nếu chưa mất dấu quá 700 ms
constexpr int64_t kUnknownFastRetryMs = 400;     // lần unknown đầu: thử lại nhanh sau 400 ms
constexpr int64_t kUnknownSlowRetryMs = 1500;    // từ lần unknown thứ 2 trở đi: giãn ra 1500 ms
constexpr int64_t kFullScanIntervalMs = 1500;    // giãn quét ESPDet toàn khung lên 1500 ms khi đang bám tốt
constexpr int64_t kPoseWaitMaxMs = 250;          // tối đa chờ 250 ms cho góc mặt đẹp trước khi vẫn cho chạy MFN

struct FaceDetectorState {
  Track tracks[kMaxTracks];
  int track_count = 0;
  int64_t last_full_scan_ms = 0;
  int64_t last_det_ms = 0;
  int64_t last_dec_ms = 0;
  float ai_fps = 0.0f;
  int64_t fps_window_start_ms = 0;
  int fps_frames = 0;
  int64_t last_mnp_ms = 0;
  int64_t last_rec_ms = 0;
  ESPDetStage *detector = nullptr;
  MNPStage *mnp = nullptr;
  SemaphoreHandle_t infer_lock = nullptr;
  SemaphoreHandle_t result_lock = nullptr;
  SemaphoreHandle_t enroll_done_sem = nullptr;
  float score_thr = kDefaultScoreThr;
  bool rec_enabled = true;
  std::vector<FaceRecord> last_faces;
  std::vector<FaceEventRecord> events;
  uint32_t event_seq = 0;
  int64_t last_latency_ms = 0;
  int64_t last_timestamp_ms = 0;
  uint16_t last_width = 0;
  uint16_t last_height = 0;
  char last_mode[16] = "det";
  bool enroll_pending = false;
  char enroll_name[32] = {0};
  char enroll_result_json[256] = {0};
};

FaceDetectorState g_state;

const Track *find_track(const std::vector<int> &box, int64_t now_ms) {
  if (box.size() != 4) {
    return nullptr;
  }
  int w = box[2] - box[0];
  int cx = (box[0] + box[2]) / 2;
  int cy = (box[1] + box[3]) / 2;
  for (int i = 0; i < g_state.track_count; ++i) {
    const Track &t = g_state.tracks[i];
    if (now_ms - t.last_seen_ms > kTrackLostGraceMs) {
      continue;
    }
    int tw = t.box[2] - t.box[0];
    int th = t.box[3] - t.box[1];
    if (tw <= 0 || th <= 0 || w * 10 < tw * 5 || w * 10 > tw * 20) {
      continue;
    }
    int side = std::max(tw, th);
    int dx = std::abs(cx - (t.box[0] + t.box[2]) / 2);
    int dy = std::abs(cy - (t.box[1] + t.box[3]) / 2);
    if (dx <= side && dy <= side) {
      return &t;
    }
  }
  return nullptr;
}

bool is_pose_ready_for_mfn(const std::vector<int> &box, const std::vector<int> &kp, int img_w, int img_h) {
  if (box.size() != 4 || kp.size() != 10) {
    return false;
  }
  int bw = box[2] - box[0];
  int bh = box[3] - box[1];
  if (bw < 28 || bh < 28) {
    return false;
  }
  if (box[0] < 2 || box[1] < 2 || box[2] > img_w - 3 || box[3] > img_h - 3) {
    return false;
  }
  // Thứ tự landmark MNP trong ESP-DL: [0..1] mắt trái, [2..3] khóe miệng trái, [4..5] mũi, [6..7] mắt phải, [8..9] khóe miệng phải.
  int min_eye_x = std::min(kp[0], kp[6]);
  int max_eye_x = std::max(kp[0], kp[6]);
  int eye_span = max_eye_x - min_eye_x;
  if (eye_span < std::max(10, bw / 5)) {
    return false;
  }
  int left_dist = kp[4] - min_eye_x;
  int right_dist = max_eye_x - kp[4];
  if (left_dist <= 0 || right_dist <= 0) {
    return false;
  }
  return std::min(left_dist, right_dist) * 4 >= std::max(left_dist, right_dist);
}

int box_area_vec(const std::vector<int> &box) {
  if (box.size() != 4) {
    return 0;
  }
  return std::max(0, box[2] - box[0]) * std::max(0, box[3] - box[1]);
}

inline void draw_rgb565be_pixel(const dl::image::img_t &img, int x, int y, uint8_t hi, uint8_t lo) {
  if (x < 0 || y < 0 || x >= img.width || y >= img.height) {
    return;
  }
  uint8_t *p = static_cast<uint8_t *>(img.data) + (y * img.width + x) * 2;
  p[0] = hi;
  p[1] = lo;
}

void draw_rgb565be_rect(const dl::image::img_t &img, int x1, int y1, int x2, int y2, uint8_t hi, uint8_t lo, int line_w) {
  for (int t = 0; t < line_w; ++t) {
    int lx1 = DL_CLIP(x1 + t, 0, img.width - 1);
    int rx2 = DL_CLIP(x2 - t, 0, img.width - 1);
    int ty1 = DL_CLIP(y1 + t, 0, img.height - 1);
    int by2 = DL_CLIP(y2 - t, 0, img.height - 1);
    for (int x = lx1; x <= rx2; ++x) {
      draw_rgb565be_pixel(img, x, ty1, hi, lo);
      draw_rgb565be_pixel(img, x, by2, hi, lo);
    }
    for (int y = ty1; y <= by2; ++y) {
      draw_rgb565be_pixel(img, lx1, y, hi, lo);
      draw_rgb565be_pixel(img, rx2, y, hi, lo);
    }
  }
}

void draw_rgb565be_dot(const dl::image::img_t &img, int cx, int cy, uint8_t hi, uint8_t lo, int r) {
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      draw_rgb565be_pixel(img, cx + dx, cy + dy, hi, lo);
    }
  }
}

void draw_rgb565be_box_for_status(const dl::image::img_t &img,
                                  const char *status,
                                  const std::vector<int> &box,
                                  const std::vector<int> &keypoint) {
  uint8_t hi = 0x07;
  uint8_t lo = 0xE0;
  if (status) {
    if (strcmp(status, "unknown") == 0) {
      hi = 0xFD;
      lo = 0x20;
    } else if (strcmp(status, "low_conf") == 0) {
      hi = 0x07;
      lo = 0xFF;
    } else if (strcmp(status, "too_far") == 0 || strcmp(status, "no_landmarks") == 0) {
      hi = 0x00;
      lo = 0x1F;
    }
  }
  if (box.size() == 4) {
    int x1 = DL_CLIP(box[0], 0, img.width - 1);
    int y1 = DL_CLIP(box[1], 0, img.height - 1);
    int x2 = DL_CLIP(box[2], 0, img.width - 1);
    int y2 = DL_CLIP(box[3], 0, img.height - 1);
    if (x2 > x1 && y2 > y1) {
      draw_rgb565be_rect(img, x1, y1, x2, y2, hi, lo, 2);
    }
  }
  for (size_t i = 0; i + 1 < keypoint.size(); i += 2) {
    int kx = DL_CLIP(keypoint[i], 0, img.width - 1);
    int ky = DL_CLIP(keypoint[i + 1], 0, img.height - 1);
    draw_rgb565be_dot(img, kx, ky, 0xF8, 0x00, 2);
  }
}

void draw_face_annotations(const dl::image::img_t &img, const std::vector<FaceRecord> &records) {
  if (!img.data) {
    return;
  }
  if (img.pix_type == dl::image::DL_IMAGE_PIX_TYPE_RGB565BE) {
    for (const auto &face : records) {
      draw_rgb565be_box_for_status(img, face.status, face.box, face.keypoint);
    }
    return;
  }

  static const std::vector<uint8_t> box_color = {0, 255, 0};
  static const std::vector<uint8_t> kp_color = {255, 0, 0};
  for (const auto &face : records) {
    if (face.box.size() == 4) {
      int x1 = DL_CLIP(face.box[0], 0, img.width - 1);
      int y1 = DL_CLIP(face.box[1], 0, img.height - 1);
      int x2 = DL_CLIP(face.box[2], 0, img.width - 1);
      int y2 = DL_CLIP(face.box[3], 0, img.height - 1);
      if (x2 > x1 && y2 > y1) {
        dl::image::draw_hollow_rectangle(img, x1, y1, x2, y2, box_color, 2);
      }
    }
    for (size_t i = 0; i + 1 < face.keypoint.size(); i += 2) {
      int kx = DL_CLIP(face.keypoint[i], 0, img.width - 1);
      int ky = DL_CLIP(face.keypoint[i + 1], 0, img.height - 1);
      dl::image::draw_point(img, kx, ky, kp_color, 2);
    }
  }
}

void record_and_log_event(const FaceRecord &r, int64_t now_ms, int64_t latency_ms) {
  FaceEventRecord ev{};
  ev.ts_ms = now_ms;
  snprintf(ev.status, sizeof(ev.status), "%s", r.status);
  snprintf(ev.name, sizeof(ev.name), "%s", r.name);
  ev.sim = r.sim;
  ev.det_score = r.score;
  ev.latency_ms = latency_ms;
  if (r.box.size() == 4) {
    for (int i = 0; i < 4; ++i) {
      ev.box[i] = r.box[i];
    }
  }

  if (g_state.result_lock && xSemaphoreTake(g_state.result_lock, portMAX_DELAY) == pdTRUE) {
    ev.seq = ++g_state.event_seq;
    if (g_state.events.size() >= kMaxEventLog) {
      g_state.events.erase(g_state.events.begin());
    }
    g_state.events.push_back(ev);
    xSemaphoreGive(g_state.result_lock);
  }

  Serial.printf(
    "[FACE_EVENT] {\"seq\":%u,\"ts_ms\":%lld,\"status\":\"%s\",\"name\":\"%s\",\"sim\":%.3f,\"det\":%.3f,\"latency_ms\":%lld,\"box\":[%d,%d,%d,%d]}\n",
    static_cast<unsigned>(ev.seq),
    static_cast<long long>(ev.ts_ms),
    ev.status,
    ev.name,
    ev.sim,
    ev.det_score,
    static_cast<long long>(ev.latency_ms),
    ev.box[0],
    ev.box[1],
    ev.box[2],
    ev.box[3]
  );
  telegram_notify_face_event(ev.status, ev.name, ev.sim);
}

bool process_pending_enroll(const dl::image::img_t &img, const std::list<dl::detect::result_t> &faces) {
  char req_name[32] = {0};
  bool do_enroll = false;

  if (xSemaphoreTake(g_state.result_lock, portMAX_DELAY) == pdTRUE) {
    if (g_state.enroll_pending) {
      do_enroll = true;
      strncpy(req_name, g_state.enroll_name, sizeof(req_name) - 1);
      req_name[sizeof(req_name) - 1] = '\0';
    }
    xSemaphoreGive(g_state.result_lock);
  }
  if (!do_enroll) {
    return false;
  }

  bool enrolled_ok = false;
  char res_json[256] = {0};
  if (faces.empty()) {
    snprintf(res_json, sizeof(res_json), "{\"ok\":false,\"error\":\"no_face\"}");
  } else {
    auto best = std::max_element(faces.begin(), faces.end(), [](const dl::detect::result_t &a, const dl::detect::result_t &b) {
      return a.box_area() < b.box_area();
    });
    int bw = (best->box.size() == 4) ? (best->box[2] - best->box[0]) : 0;
    int bh = (best->box.size() == 4) ? (best->box[3] - best->box[1]) : 0;

    if (bw < kMinEnrollFacePx || bh < kMinEnrollFacePx) {
      snprintf(res_json, sizeof(res_json), "{\"ok\":false,\"error\":\"face_too_small\"}");
    } else if (best->keypoint.size() != 10) {
      snprintf(res_json, sizeof(res_json), "{\"ok\":false,\"error\":\"no_landmarks\"}");
    } else {
      char err_msg[64] = {0};
      int person_samples = 0;
      int ret = face_recognizer_enroll(img, best->keypoint, req_name, err_msg, sizeof(err_msg), &person_samples);
      if (ret > 0) {
        enrolled_ok = true;
        snprintf(
          res_json,
          sizeof(res_json),
          "{\"ok\":true,\"name\":\"%s\",\"samples\":%d,\"total_samples\":%d}",
          req_name,
          person_samples,
          face_recognizer_get_sample_count()
        );
      } else {
        snprintf(
          res_json,
          sizeof(res_json),
          "{\"ok\":false,\"error\":\"%s\"}",
          err_msg[0] ? err_msg : "enroll_failed"
        );
      }
    }
  }

  if (xSemaphoreTake(g_state.result_lock, portMAX_DELAY) == pdTRUE) {
    snprintf(g_state.enroll_result_json, sizeof(g_state.enroll_result_json), "%s", res_json);
    g_state.enroll_pending = false;
    xSemaphoreGive(g_state.result_lock);
  }
  xSemaphoreGive(g_state.enroll_done_sem);
  return enrolled_ok;
}

}  // namespace

bool face_detector_init() {
  if (g_state.detector && g_state.mnp && g_state.infer_lock && g_state.result_lock && g_state.enroll_done_sem) {
    return true;
  }
  if (!g_state.infer_lock) {
    g_state.infer_lock = xSemaphoreCreateMutex();
  }
  if (!g_state.result_lock) {
    g_state.result_lock = xSemaphoreCreateMutex();
  }
  if (!g_state.enroll_done_sem) {
    g_state.enroll_done_sem = xSemaphoreCreateBinary();
  }
  if (!g_state.infer_lock || !g_state.result_lock || !g_state.enroll_done_sem) {
    ESP_LOGE(TAG, "Failed to create face detector sync primitives");
    return false;
  }
  if (xSemaphoreTake(g_state.infer_lock, portMAX_DELAY) != pdTRUE) {
    return false;
  }
#if CONFIG_SPIRAM_USE_MALLOC
  // Route small C++ graph/operator allocations inside ESP-DL models to OPI PSRAM
  // so internal DRAM stays unfragmented for WiFi/lwIP/HTTPD sockets.
#ifdef CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL
  constexpr size_t kDefaultExtmemLimit = CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL;
#else
  constexpr size_t kDefaultExtmemLimit = 4096;
#endif
  heap_caps_malloc_extmem_enable(0);
#endif
  if (!g_state.detector) {
    g_state.detector = new ESPDetStage(espdet_pico_224_224_face_espdl, g_state.score_thr, kDefaultNmsThr);
  }
  if (!g_state.mnp) {
    g_state.mnp = new MNPStage(human_face_detect_mnp_espdl, kMnpLandmarkThr, kMnpNmsThr);
  }
#if CONFIG_SPIRAM_USE_MALLOC
  heap_caps_malloc_extmem_enable(kDefaultExtmemLimit);
#endif
  xSemaphoreGive(g_state.infer_lock);

  bool rec_ok = face_recognizer_init();
  ESP_LOGI(
    TAG,
    "ESPDet 224 + MNP + MFN_S8_V1 every-frame mode initialized (det_thr=%.2f, rec_ok=%d)",
    g_state.score_thr,
    rec_ok ? 1 : 0
  );
  return g_state.detector != nullptr && g_state.mnp != nullptr && rec_ok;
}

void face_detector_set_threshold(float score_thr) {
  float clamped = std::max(0.10f, std::min(0.90f, score_thr));
  g_state.score_thr = clamped;
  if (g_state.infer_lock && xSemaphoreTake(g_state.infer_lock, pdMS_TO_TICKS(800)) == pdTRUE) {
    if (g_state.detector) {
      g_state.detector->set_score_thr(clamped, 0);
    }
    xSemaphoreGive(g_state.infer_lock);
  }
}

int face_detector_get_threshold_pct() {
  return static_cast<int>(g_state.score_thr * 100.0f + 0.5f);
}

void face_detector_set_rec_enabled(bool enabled) {
  g_state.rec_enabled = enabled;
}

bool face_detector_get_rec_enabled() {
  return g_state.rec_enabled;
}

void face_detector_set_rec_threshold(float thr) {
  face_recognizer_set_threshold(thr);
}

int face_detector_get_rec_threshold_pct() {
  return face_recognizer_get_threshold_pct();
}

bool face_detector_has_pending_enroll() {
  if (!g_state.result_lock) {
    return false;
  }
  bool pending = false;
  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(50)) == pdTRUE) {
    pending = g_state.enroll_pending;
    xSemaphoreGive(g_state.result_lock);
  }
  return pending;
}

int face_detector_request_enroll(const char *name, char *json_buf, size_t buf_size, uint32_t timeout_ms) {
  if (!json_buf || buf_size == 0) {
    return 0;
  }
  if (!face_detector_init()) {
    return snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"init_failed\"}");
  }
  if (!name || !*name) {
    return snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"invalid_name\"}");
  }

  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(300)) != pdTRUE) {
    return snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"busy\"}");
  }
  if (g_state.enroll_pending) {
    xSemaphoreGive(g_state.result_lock);
    return snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"enroll_in_progress\"}");
  }
  while (xSemaphoreTake(g_state.enroll_done_sem, 0) == pdTRUE) {}
  g_state.enroll_pending = true;
  strncpy(g_state.enroll_name, name, sizeof(g_state.enroll_name) - 1);
  g_state.enroll_name[sizeof(g_state.enroll_name) - 1] = '\0';
  g_state.enroll_result_json[0] = '\0';
  xSemaphoreGive(g_state.result_lock);

  bool got = xSemaphoreTake(g_state.enroll_done_sem, pdMS_TO_TICKS(timeout_ms)) == pdTRUE;
  int n = 0;
  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(300)) == pdTRUE) {
    if (got && g_state.enroll_result_json[0] != '\0') {
      n = snprintf(json_buf, buf_size, "%s", g_state.enroll_result_json);
    } else {
      g_state.enroll_pending = false;
      n = snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"timeout\"}");
    }
    xSemaphoreGive(g_state.result_lock);
  } else {
    n = snprintf(json_buf, buf_size, "{\"ok\":false,\"error\":\"busy\"}");
  }
  return n;
}

int face_detector_get_enrolled_json(char *buf, size_t buf_size) {
  return face_recognizer_get_list_json(buf, buf_size);
}

int face_detector_delete_person(const char *name) {
  return face_recognizer_delete_person(name);
}

bool face_detector_clear_enrolled() {
  return face_recognizer_clear_all();
}

int face_detector_get_recommended_delay_ms() {
  // Chừa 5 ms trên Core 1 để stream_httpd/camera_httpd phản hồi mượt khi MNP track chạy FPS cao.
  return 5;
}

int face_detector_detect(dl::image::img_t &img, bool draw_annotations) {
  if (!img.data || img.width == 0 || img.height == 0) {
    return 0;
  }
  if (!face_detector_init()) {
    return 0;
  }
  if (xSemaphoreTake(g_state.infer_lock, portMAX_DELAY) != pdTRUE) {
    return 0;
  }

  int64_t t_start = esp_timer_get_time();
  int64_t now_start_ms = t_start / 1000;

  const bool enroll_now = g_state.enroll_pending;
  int64_t det_us = 0;
  int64_t mnp_us = 0;
  int64_t rec_us = 0;
  bool used_mnp_track = false;
  std::list<dl::detect::result_t> tracked_faces;
  std::list<dl::detect::result_t> *faces_ptr = nullptr;

  if (!enroll_now && g_state.track_count > 0 && g_state.mnp &&
      (now_start_ms - g_state.last_full_scan_ms) < kFullScanIntervalMs) {
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < g_state.track_count; ++i) {
      dl::detect::result_t cand;
      if (!g_state.mnp->track_face(img, g_state.tracks[i].box, cand)) {
        continue;
      }
      int cx = (cand.box[0] + cand.box[2]) / 2;
      int cy = (cand.box[1] + cand.box[3]) / 2;
      int side = std::max(cand.box[2] - cand.box[0], cand.box[3] - cand.box[1]);
      bool dup = false;
      for (const auto &prev : tracked_faces) {
        int px = (prev.box[0] + prev.box[2]) / 2;
        int py = (prev.box[1] + prev.box[3]) / 2;
        int pside = std::max(prev.box[2] - prev.box[0], prev.box[3] - prev.box[1]);
        int ref = std::min(side, pside);
        if (std::abs(cx - px) * 2 <= ref && std::abs(cy - py) * 2 <= ref) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        tracked_faces.push_back(std::move(cand));
      }
    }
    mnp_us += esp_timer_get_time() - t0;
    if (!tracked_faces.empty()) {
      used_mnp_track = true;
      faces_ptr = &tracked_faces;
    }
  }

  if (!used_mnp_track) {
    int64_t t0 = esp_timer_get_time();
    std::list<dl::detect::result_t> &det_faces = g_state.detector->run(img);
    int64_t t1 = esp_timer_get_time();
    det_us = t1 - t0;
    g_state.last_full_scan_ms = t1 / 1000;
    faces_ptr = &det_faces;
    // Landmarks chỉ tính trước khi cần enroll; còn lại tính lười (chỉ cho mặt cần nhận diện lại).
    if (enroll_now && !faces_ptr->empty() && g_state.mnp) {
      int64_t tm0 = esp_timer_get_time();
      g_state.mnp->attach_landmarks(img, *faces_ptr);
      mnp_us += esp_timer_get_time() - tm0;
    }
  }

  std::list<dl::detect::result_t> &faces = *faces_ptr;
  vTaskDelay(1);
  process_pending_enroll(img, faces);

  std::vector<FaceRecord> records;
  records.reserve(faces.size());
  for (const auto &f : faces) {
    if (f.box.size() != 4) {
      continue;
    }
    FaceRecord rec;
    rec.score = f.score;
    rec.box = f.box;
    rec.keypoint = f.keypoint;
    records.push_back(std::move(rec));
  }

  std::sort(records.begin(), records.end(), [](const FaceRecord &a, const FaceRecord &b) {
    return box_area_vec(a.box) > box_area_vec(b.box);
  });

  bool rec_on = g_state.rec_enabled;
  int total_samples = rec_on ? face_recognizer_get_sample_count() : 0;
  int mfn_calls = 0;
  int reused_calls = 0;
  Track next_tracks[kMaxTracks];
  int next_track_count = 0;

  for (FaceRecord &rec : records) {
    if (!rec_on) {
      snprintf(rec.status, sizeof(rec.status), "det_only");
      continue;
    }
    if (total_samples == 0) {
      snprintf(rec.status, sizeof(rec.status), "unknown");
      rec.name[0] = '\0';
      rec.sim = 0.0f;
      rec.confirmed = false;
      int64_t ev_now_ms = esp_timer_get_time() / 1000;
      int64_t ev_latency_ms = (esp_timer_get_time() - t_start) / 1000;
      record_and_log_event(rec, ev_now_ms, ev_latency_ms);
      continue;
    }

    int64_t loop_now_ms = esp_timer_get_time() / 1000;
    const Track *tr = find_track(rec.box, loop_now_ms);
    if (tr && tr->matched) {
      // Session Lock: khi track đã xác thực được tên, không chạy lại MFN chừng nào MNP còn bám dính mặt.
      snprintf(rec.status, sizeof(rec.status), "matched");
      strncpy(rec.name, tr->name, sizeof(rec.name) - 1);
      rec.name[sizeof(rec.name) - 1] = '\0';
      rec.sim = tr->sim;
      rec.confirmed = true;
      if (next_track_count < kMaxTracks) {
        Track &nt = next_tracks[next_track_count++];
        for (int k = 0; k < 4; ++k) nt.box[k] = rec.box.size() == 4 ? rec.box[k] : tr->box[k];
        snprintf(nt.name, sizeof(nt.name), "%s", tr->name);
        nt.sim = tr->sim;
        nt.matched = true;
        nt.unknown_attempts = 0;
        nt.first_seen_ms = tr->first_seen_ms > 0 ? tr->first_seen_ms : loop_now_ms;
        nt.last_seen_ms = loop_now_ms;
        nt.rec_ms = tr->rec_ms;
      }
      ++reused_calls;
      continue;
    }

    if (tr && !tr->matched && tr->rec_ms > 0) {
      int64_t retry_ms = (tr->unknown_attempts <= 1) ? kUnknownFastRetryMs : kUnknownSlowRetryMs;
      if ((loop_now_ms - tr->rec_ms) < retry_ms) {
        snprintf(rec.status, sizeof(rec.status), "unknown");
        rec.name[0] = '\0';
        rec.sim = tr->sim;
        rec.confirmed = false;
        if (next_track_count < kMaxTracks) {
          Track &nt = next_tracks[next_track_count++];
          for (int k = 0; k < 4; ++k) nt.box[k] = rec.box.size() == 4 ? rec.box[k] : tr->box[k];
          nt.name[0] = '\0';
          nt.sim = tr->sim;
          nt.matched = false;
          nt.unknown_attempts = tr->unknown_attempts;
          nt.first_seen_ms = tr->first_seen_ms > 0 ? tr->first_seen_ms : loop_now_ms;
          nt.last_seen_ms = loop_now_ms;
          nt.rec_ms = tr->rec_ms;
        }
        ++reused_calls;
        continue;
      }
    }

    if (rec.keypoint.size() != 10 && g_state.mnp && rec.box.size() == 4) {
      int64_t t0 = esp_timer_get_time();
      std::list<dl::detect::result_t> one;
      dl::detect::result_t r;
      r.category = 0;
      r.score = rec.score;
      r.box = rec.box;
      one.push_back(std::move(r));
      g_state.mnp->attach_landmarks(img, one);
      if (one.front().keypoint.size() == 10) {
        rec.keypoint = one.front().keypoint;
      }
      mnp_us += esp_timer_get_time() - t0;
    }
    if (rec.keypoint.size() != 10) {
      snprintf(rec.status, sizeof(rec.status), "no_landmarks");
      continue;
    }

    int64_t first_seen = (tr && tr->first_seen_ms > 0) ? tr->first_seen_ms : loop_now_ms;
    bool pose_ok = is_pose_ready_for_mfn(rec.box, rec.keypoint, img.width, img.height);
    if (!pose_ok && (loop_now_ms - first_seen) < kPoseWaitMaxMs) {
      // Pose/Edge gate nhẹ: nhường frame nghiêng/chạm mép để MNP bám tiếp tới frame thẳng hơn (tối đa 250 ms).
      snprintf(rec.status, sizeof(rec.status), "%s", (tr && tr->rec_ms > 0) ? "unknown" : "low_conf");
      rec.name[0] = '\0';
      rec.sim = tr ? tr->sim : 0.0f;
      rec.confirmed = false;
      if (next_track_count < kMaxTracks && rec.box.size() == 4) {
        Track &nt = next_tracks[next_track_count++];
        for (int k = 0; k < 4; ++k) nt.box[k] = rec.box[k];
        nt.name[0] = '\0';
        nt.sim = rec.sim;
        nt.matched = false;
        nt.unknown_attempts = tr ? tr->unknown_attempts : 0;
        nt.first_seen_ms = first_seen;
        nt.last_seen_ms = loop_now_ms;
        nt.rec_ms = tr ? tr->rec_ms : 0;
      }
      ++reused_calls;
      continue;
    }

    int64_t t1 = esp_timer_get_time();
    FaceRecMatch m = face_recognizer_identify(img, rec.keypoint);
    rec_us += esp_timer_get_time() - t1;
    ++mfn_calls;
    rec.sim = m.similarity;
    if (m.matched) {
      snprintf(rec.status, sizeof(rec.status), "matched");
      strncpy(rec.name, m.name, sizeof(rec.name) - 1);
      rec.name[sizeof(rec.name) - 1] = '\0';
      rec.confirmed = true;
    } else {
      snprintf(rec.status, sizeof(rec.status), "unknown");
      rec.name[0] = '\0';
      rec.confirmed = false;
    }
    if (next_track_count < kMaxTracks && rec.box.size() == 4) {
      Track &nt = next_tracks[next_track_count++];
      for (int k = 0; k < 4; ++k) nt.box[k] = rec.box[k];
      snprintf(nt.name, sizeof(nt.name), "%s", rec.name);
      nt.sim = rec.sim;
      nt.matched = m.matched;
      nt.unknown_attempts = m.matched ? 0 : ((tr ? tr->unknown_attempts : 0) + 1);
      nt.first_seen_ms = first_seen;
      nt.last_seen_ms = esp_timer_get_time() / 1000;
      nt.rec_ms = nt.last_seen_ms;
    }
    int64_t ev_now_ms = esp_timer_get_time() / 1000;
    int64_t ev_latency_ms = (esp_timer_get_time() - t_start) / 1000;
    record_and_log_event(rec, ev_now_ms, ev_latency_ms);
    vTaskDelay(1);
  }

  for (int i = 0; i < next_track_count; ++i) {
    g_state.tracks[i] = next_tracks[i];
  }
  g_state.track_count = next_track_count;
  g_state.last_det_ms = det_us / 1000;
  {
    int64_t fps_now = esp_timer_get_time() / 1000;
    if (g_state.fps_window_start_ms == 0) {
      g_state.fps_window_start_ms = fps_now;
    }
    ++g_state.fps_frames;
    if (fps_now - g_state.fps_window_start_ms >= 2000) {
      g_state.ai_fps = g_state.fps_frames * 1000.0f / static_cast<float>(fps_now - g_state.fps_window_start_ms);
      g_state.fps_window_start_ms = fps_now;
      g_state.fps_frames = 0;
    }
  }
  g_state.last_mnp_ms = mnp_us / 1000;
  g_state.last_rec_ms = rec_us / 1000;

  const char *mode_str = (mfn_calls > 0) ? "det+rec" : (used_mnp_track ? "mnp_track" : (reused_calls > 0 ? "track" : "det"));
  int64_t elapsed_ms = (esp_timer_get_time() - t_start) / 1000;

  if (draw_annotations && !records.empty()) {
    draw_face_annotations(img, records);
  }

  int count = static_cast<int>(records.size());
  int64_t done_ms = esp_timer_get_time() / 1000;

  static int64_t s_last_det_log_ms = 0;
  if (count > 0) {
    s_last_det_log_ms = done_ms;
    const auto &f0 = records.front();
    int bw = f0.box.size() == 4 ? (f0.box[2] - f0.box[0]) : 0;
    int bh = f0.box.size() == 4 ? (f0.box[3] - f0.box[1]) : 0;
    Serial.printf(
      "[DET] mode=%s faces=%d det=%.2f size=%dx%d status=%s name=%s lat=%lldms\n",
      mode_str,
      count,
      f0.score,
      bw,
      bh,
      f0.status,
      f0.name[0] ? f0.name : "-",
      static_cast<long long>(elapsed_ms)
    );
  } else if ((done_ms - s_last_det_log_ms) >= 3000) {
    s_last_det_log_ms = done_ms;
    Serial.printf(
      "[DET] mode=%s faces=0 lat=%lldms (free_int=%u)\n",
      mode_str,
      static_cast<long long>(elapsed_ms),
      static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL))
    );
  }

  if (xSemaphoreTake(g_state.result_lock, portMAX_DELAY) == pdTRUE) {
    g_state.last_faces = std::move(records);
    g_state.last_latency_ms = elapsed_ms;
    g_state.last_timestamp_ms = done_ms;
    g_state.last_width = img.width;
    g_state.last_height = img.height;
    snprintf(g_state.last_mode, sizeof(g_state.last_mode), "%s", mode_str);
    xSemaphoreGive(g_state.result_lock);
  }

  xSemaphoreGive(g_state.infer_lock);
  return count;
}

int face_detector_detect_rgb565(uint8_t *rgb565_buf, uint16_t width, uint16_t height, bool draw_annotations) {
  if (!rgb565_buf || width == 0 || height == 0) {
    return 0;
  }
  dl::image::img_t img = {
    .data = rgb565_buf,
    .width = width,
    .height = height,
    .pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE,
  };
  g_state.last_dec_ms = 0;
  return face_detector_detect(img, draw_annotations);
}

void face_detector_draw_cached_rgb565(uint8_t *rgb565_buf, uint16_t width, uint16_t height) {
  if (!rgb565_buf || width == 0 || height == 0 || !g_state.result_lock) {
    return;
  }
  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(10)) != pdTRUE) {
    return;
  }
  int64_t now_ms = esp_timer_get_time() / 1000;
  if (!g_state.last_faces.empty() && g_state.last_width == width && g_state.last_height == height &&
      (now_ms - g_state.last_timestamp_ms) < 1200) {
    dl::image::img_t img = {
      .data = rgb565_buf,
      .width = width,
      .height = height,
      .pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE,
    };
    for (const auto &rec : g_state.last_faces) {
      draw_rgb565be_box_for_status(img, rec.status, rec.box, rec.keypoint);
    }
  }
  xSemaphoreGive(g_state.result_lock);
}

int face_detector_detect_jpeg(const uint8_t *jpg_buf,
                              size_t jpg_len,
                              bool draw_annotations,
                              uint8_t **out_jpg,
                              size_t *out_len) {
  if (!jpg_buf || jpg_len == 0) {
    return 0;
  }
  dl::image::jpeg_img_t src_jpeg = {
    .data = const_cast<uint8_t *>(jpg_buf),
    .data_len = jpg_len,
  };
  int64_t t_dec0 = esp_timer_get_time();
  dl::image::img_t rgb_img = dl::image::sw_decode_jpeg(src_jpeg, dl::image::DL_IMAGE_PIX_TYPE_RGB888);
  if (!rgb_img.data) {
    return 0;
  }
  g_state.last_dec_ms = (esp_timer_get_time() - t_dec0) / 1000;
  int count = face_detector_detect(rgb_img, draw_annotations);
  if (draw_annotations && count > 0 && out_jpg && out_len) {
    dl::image::jpeg_img_t encoded = dl::image::sw_encode_jpeg(rgb_img, 80);
    if (encoded.data && encoded.data_len > 0) {
      *out_jpg = static_cast<uint8_t *>(encoded.data);
      *out_len = encoded.data_len;
    } else if (encoded.data) {
      free(encoded.data);
    }
  }
  free(rgb_img.data);
  return count;
}

int face_detector_get_json(char *buf, size_t buf_size, bool enabled) {
  if (!buf || buf_size == 0) {
    return 0;
  }
  bool rec_on = g_state.rec_enabled;
  const char *model_name = rec_on ? "espdet_pico_224_mnp_mfn" : "espdet_pico_224_mnp";

  if (!g_state.result_lock) {
    return snprintf(
      buf,
      buf_size,
      "{\"enabled\":%s,\"model\":\"%s\",\"mode\":\"init\",\"rec_enabled\":%s,\"rec_thr_pct\":%d,\"event_seq\":0,\"enrolled_samples\":0,\"threshold_pct\":%d,\"count\":0,\"faces\":[],\"last_event\":null}",
      enabled ? "true" : "false",
      model_name,
      rec_on ? "true" : "false",
      face_detector_get_rec_threshold_pct(),
      face_detector_get_threshold_pct()
    );
  }
  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(300)) != pdTRUE) {
    return snprintf(
      buf,
      buf_size,
      "{\"enabled\":%s,\"model\":\"%s\",\"error\":\"busy\",\"faces\":[]}",
      enabled ? "true" : "false",
      model_name
    );
  }

  int enrolled_samples = face_recognizer_get_sample_count();
  int n = snprintf(
    buf,
    buf_size,
    "{\"enabled\":%s,\"model\":\"%s\",\"mode\":\"%s\",\"rec_enabled\":%s,\"rec_thr_pct\":%d,\"event_seq\":%u,\"enrolled_samples\":%d,\"threshold_pct\":%d,\"detect_h\":%d,\"count\":%u,\"latency_ms\":%lld,\"ai_fps\":%.1f,\"dec_ms\":%lld,\"det_ms\":%lld,\"mnp_ms\":%lld,\"rec_ms\":%lld,\"timestamp_ms\":%lld,\"width\":%u,\"height\":%u,\"free_int\":%u,\"largest_int\":%u,\"faces\":[",
    enabled ? "true" : "false",
    model_name,
    g_state.last_mode,
    rec_on ? "true" : "false",
    face_detector_get_rec_threshold_pct(),
    static_cast<unsigned>(g_state.event_seq),
    enrolled_samples,
    face_detector_get_threshold_pct(),
    kModelInputSize,
    static_cast<unsigned>(g_state.last_faces.size()),
    static_cast<long long>(g_state.last_latency_ms),
    static_cast<double>(g_state.ai_fps),
    static_cast<long long>(g_state.last_dec_ms),
    static_cast<long long>(g_state.last_det_ms),
    static_cast<long long>(g_state.last_mnp_ms),
    static_cast<long long>(g_state.last_rec_ms),
    static_cast<long long>(g_state.last_timestamp_ms),
    static_cast<unsigned>(g_state.last_width),
    static_cast<unsigned>(g_state.last_height),
    static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
    static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL))
  );

  for (size_t i = 0; i < g_state.last_faces.size() && n > 0 && static_cast<size_t>(n) < buf_size; ++i) {
    const auto &f = g_state.last_faces[i];
    if (i > 0) {
      n += snprintf(buf + n, buf_size - n, ",");
    }
    int x1 = f.box.size() > 0 ? f.box[0] : 0;
    int y1 = f.box.size() > 1 ? f.box[1] : 0;
    int x2 = f.box.size() > 2 ? f.box[2] : 0;
    int y2 = f.box.size() > 3 ? f.box[3] : 0;
    n += snprintf(
      buf + n,
      buf_size - n,
      "{\"score\":%.3f,\"status\":\"%s\",\"name\":\"%s\",\"sim\":%.3f,\"confirmed\":%s,\"box\":[%d,%d,%d,%d],\"keypoints\":[",
      f.score,
      f.status,
      f.name,
      f.sim,
      f.confirmed ? "true" : "false",
      x1,
      y1,
      x2,
      y2
    );
    for (size_t k = 0; k < f.keypoint.size() && static_cast<size_t>(n) < buf_size; ++k) {
      n += snprintf(buf + n, buf_size - n, "%s%d", (k > 0 ? "," : ""), f.keypoint[k]);
    }
    n += snprintf(buf + n, buf_size - n, "]}");
  }
  if (n > 0 && static_cast<size_t>(n) + 180 < buf_size) {
    if (!g_state.events.empty()) {
      const FaceEventRecord &ev = g_state.events.back();
      n += snprintf(
        buf + n,
        buf_size - n,
        "],\"last_event\":{\"seq\":%u,\"ts_ms\":%lld,\"status\":\"%s\",\"name\":\"%s\",\"sim\":%.3f,\"det\":%.3f,\"latency_ms\":%lld,\"box\":[%d,%d,%d,%d]}}",
        static_cast<unsigned>(ev.seq),
        static_cast<long long>(ev.ts_ms),
        ev.status,
        ev.name,
        ev.sim,
        ev.det_score,
        static_cast<long long>(ev.latency_ms),
        ev.box[0],
        ev.box[1],
        ev.box[2],
        ev.box[3]
      );
    } else {
      n += snprintf(buf + n, buf_size - n, "],\"last_event\":null}");
    }
  } else if (n > 0 && static_cast<size_t>(n) + 4 < buf_size) {
    n += snprintf(buf + n, buf_size - n, "]}");
  } else {
    buf[buf_size - 1] = '\0';
  }

  xSemaphoreGive(g_state.result_lock);
  return n;
}

int face_detector_get_events_json(char *buf, size_t buf_size) {
  if (!buf || buf_size == 0) {
    return 0;
  }
  if (!g_state.result_lock || xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(300)) != pdTRUE) {
    return snprintf(buf, buf_size, "{\"seq\":0,\"events\":[]}");
  }

  int n = snprintf(buf, buf_size, "{\"seq\":%u,\"events\":[", static_cast<unsigned>(g_state.event_seq));
  size_t count = 0;
  for (auto it = g_state.events.rbegin();
       it != g_state.events.rend() && count < 12 && n > 0 && static_cast<size_t>(n) + 160 < buf_size;
       ++it, ++count) {
    if (count > 0) {
      n += snprintf(buf + n, buf_size - n, ",");
    }
    const FaceEventRecord &ev = *it;
    n += snprintf(
      buf + n,
      buf_size - n,
      "{\"seq\":%u,\"ts_ms\":%lld,\"status\":\"%s\",\"name\":\"%s\",\"sim\":%.3f,\"det\":%.3f,\"latency_ms\":%lld,\"box\":[%d,%d,%d,%d]}",
      static_cast<unsigned>(ev.seq),
      static_cast<long long>(ev.ts_ms),
      ev.status,
      ev.name,
      ev.sim,
      ev.det_score,
      static_cast<long long>(ev.latency_ms),
      ev.box[0],
      ev.box[1],
      ev.box[2],
      ev.box[3]
    );
  }
  if (n > 0 && static_cast<size_t>(n) + 4 < buf_size) {
    n += snprintf(buf + n, buf_size - n, "]}");
  } else {
    buf[buf_size - 1] = '\0';
  }

  xSemaphoreGive(g_state.result_lock);
  return n;
}

void face_detector_clear_events() {
  if (!g_state.result_lock) {
    return;
  }
  if (xSemaphoreTake(g_state.result_lock, pdMS_TO_TICKS(300)) == pdTRUE) {
    g_state.events.clear();
    xSemaphoreGive(g_state.result_lock);
  }
}

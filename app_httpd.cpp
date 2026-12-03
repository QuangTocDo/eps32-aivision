// Copyright 2015-2016 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "Arduino.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "fb_gfx.h"
#include "esp32-hal-ledc.h"
#include "sdkconfig.h"
#include "camera_index.h"
#include "board_config.h"
#include "face_detector.h"
#include "telegram_notify.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <algorithm>
#include <atomic>
#include <stdarg.h>

#if defined(ARDUINO_ARCH_ESP32) && defined(CONFIG_ARDUHAL_ESP_LOG)
#include "esp32-hal-log.h"
#endif

// LED FLASH setup
#if defined(LED_GPIO_NUM)
#define CONFIG_LED_MAX_INTENSITY 255

int led_duty = 0;
bool isStreaming = false;

#endif

typedef struct {
  httpd_req_t *req;
  size_t len;
} jpg_chunking_t;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %d.%06d\r\n\r\n";

httpd_handle_t stream_httpd = NULL;
httpd_handle_t camera_httpd = NULL;

static std::atomic<int8_t> detection_enabled{1};
static std::atomic<int64_t> g_detect_pause_until_ms{0};
static int g_roi_zoom = 1;
static int g_roi_pan = 0;
static int g_roi_tilt = 0;
static char g_http_json_buf[2048];

static bool is_detection_active() {
  if (detection_enabled.load() == 0) {
    return false;
  }
  int64_t until_ms = g_detect_pause_until_ms.load();
  if (until_ms > 0) {
    int64_t now_ms = esp_timer_get_time() / 1000;
    if (now_ms < until_ms) {
      return false;
    }
    g_detect_pause_until_ms.store(0);
  }
  return true;
}

bool apply_camera_roi(int zoom_level, int pan_pct, int tilt_pct);
bool camera_reinit_hw();  // định nghĩa trong CameraWebServer.ino

namespace {

// Đọc kích thước thật (SOF) trong header JPEG; false nếu không tìm thấy.
bool jpeg_dims(const uint8_t *d, size_t n, int &w, int &h) {
  if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) {
    return false;
  }
  size_t i = 2;
  while (i + 9 < n) {
    if (d[i] != 0xFF) {
      ++i;
      continue;
    }
    uint8_t m = d[i + 1];
    if (m == 0xFF) {
      ++i;
      continue;
    }
    if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
      h = (d[i + 5] << 8) | d[i + 6];
      w = (d[i + 7] << 8) | d[i + 8];
      return true;
    }
    size_t seg = (d[i + 2] << 8) | d[i + 3];
    i += 2 + seg;
  }
  return false;
}

constexpr size_t kMaxSharedJpgBytes = 96 * 1024;
constexpr size_t kMaxWorkFrameBytes = 160 * 1024;  // Fits 320x240 RGB565 (153,600 B) and JPEG frames

SemaphoreHandle_t g_cam_mutex = nullptr;
SemaphoreHandle_t g_latest_jpg_mutex = nullptr;

uint8_t *g_latest_jpg_buf = nullptr;
size_t g_latest_jpg_len = 0;

std::atomic<bool> g_ai_ready{false};
std::atomic<bool> g_stream_active{false};
std::atomic<uint32_t> g_stream_gen{0};
std::atomic<int64_t> g_last_stream_push_ms{0};

void ensure_cam_mutex() {
  if (!g_cam_mutex) {
    g_cam_mutex = xSemaphoreCreateMutex();
  }
}

camera_fb_t *locked_fb_get() {
  if (!g_cam_mutex) {
    return esp_camera_fb_get();
  }
  if (xSemaphoreTake(g_cam_mutex, pdMS_TO_TICKS(400)) != pdTRUE) {
    return nullptr;
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    xSemaphoreGive(g_cam_mutex);
  }
  return fb;
}

void locked_fb_return(camera_fb_t *fb) {
  if (fb) {
    esp_camera_fb_return(fb);
  }
  if (g_cam_mutex) {
    xSemaphoreGive(g_cam_mutex);
  }
}

void push_latest_jpg(const uint8_t *buf, size_t len) {
  if (!buf || len == 0 || len > kMaxSharedJpgBytes || !g_latest_jpg_buf || !g_latest_jpg_mutex) {
    return;
  }
  int64_t now_ms = esp_timer_get_time() / 1000;
  if (xSemaphoreTake(g_latest_jpg_mutex, 0) != pdTRUE) {
    return;
  }
  if (g_latest_jpg_len == 0 || (now_ms - g_last_stream_push_ms.load()) >= 120) {
    memcpy(g_latest_jpg_buf, buf, len);
    g_latest_jpg_len = len;
    g_last_stream_push_ms.store(now_ms);
  }
  xSemaphoreGive(g_latest_jpg_mutex);
}

// Camera ngừng trả frame (treo sau khi đổi chế độ): init lại phần cứng rồi áp lại ROI đã lưu.
void camera_recover() {
  ensure_cam_mutex();
  if (g_cam_mutex && xSemaphoreTake(g_cam_mutex, pdMS_TO_TICKS(4000)) != pdTRUE) {
    Serial.println("[cam] recover skipped (mutex busy)");
    return;
  }
  Serial.println("[cam] no frames -> re-initialising camera");
  bool ok = camera_reinit_hw();
  if (g_cam_mutex) {
    xSemaphoreGive(g_cam_mutex);
  }
  Serial.printf("[cam] re-init %s\n", ok ? "OK" : "FAILED");
  if (ok) {
    apply_camera_roi(g_roi_zoom, g_roi_pan, g_roi_tilt);
  }
}

void face_detect_task(void *arg) {
  (void)arg;
  uint8_t *work_buf = static_cast<uint8_t *>(heap_caps_malloc(kMaxWorkFrameBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (!work_buf) {
    work_buf = static_cast<uint8_t *>(malloc(kMaxWorkFrameBytes));
  }
  if (!work_buf) {
    log_e("Failed to allocate face_detect_task work buffer");
    Serial.println("[ai] FAILED to allocate face_detect_task work buffer");
    vTaskDelete(NULL);
    return;
  }

  while (!g_ai_ready.load()) {
    vTaskDelay(pdMS_TO_TICKS(50));
  }
  vTaskDelay(pdMS_TO_TICKS(150));

  while (true) {
    if (!is_detection_active() && !face_detector_has_pending_enroll()) {
      vTaskDelay(pdMS_TO_TICKS(150));
      continue;
    }

    // Lấy frame mới nhất trực tiếp từ camera (GRAB_LATEST) thay vì chờ stream chép sang -> bớt trễ.
    size_t work_len = 0;
    pixformat_t work_fmt = PIXFORMAT_JPEG;
    uint16_t work_w = 0;
    uint16_t work_h = 0;
    static int s_fb_fail = 0;
    static int64_t s_last_recover_ms = 0;
    camera_fb_t *fb = locked_fb_get();
    if (!fb) {
      int64_t rec_now = esp_timer_get_time() / 1000;
      if (++s_fb_fail >= 3 && rec_now - s_last_recover_ms > 20000) {
        s_last_recover_ms = rec_now;
        s_fb_fail = 0;
        camera_recover();
      }
    } else {
      s_fb_fail = 0;
    }
    if (fb) {
      if (fb->format == PIXFORMAT_RGB565 && fb->len > 0 && fb->len <= kMaxWorkFrameBytes) {
        memcpy(work_buf, fb->buf, fb->len);
        work_fmt = PIXFORMAT_RGB565;
        work_w = fb->width;
        work_h = fb->height;
        work_len = fb->len;
      } else if (fb->format == PIXFORMAT_JPEG && fb->len > 0 && fb->len <= kMaxWorkFrameBytes) {
        memcpy(work_buf, fb->buf, fb->len);
        work_fmt = PIXFORMAT_JPEG;
        work_len = fb->len;
      }
      locked_fb_return(fb);
    }

    if (work_len > 0) {
      // Camera đôi khi giữ sai độ phân giải sau khi khởi động (640x480 / 320x320) -> AI chậm gấp nhiều lần.
      // Kiểm tra kích thước frame và tự áp lại ROI 320x240; nếu 2 lần liên tiếp không hết thì phục hồi camera.
      int fw = 0, fh = 0;
      bool dims_known = false;
      if (work_fmt == PIXFORMAT_RGB565) {
        dims_known = true;
        fw = work_w;
        fh = work_h;
      } else {
        dims_known = jpeg_dims(work_buf, work_len, fw, fh);
      }
      static int s_bad_dim_retries = 0;
      if (dims_known && (fw != 320 || fh != 240)) {
        static int64_t s_last_fix_ms = 0;
        int64_t fix_now = esp_timer_get_time() / 1000;
        if (fix_now - s_last_fix_ms > 2500) {
          s_last_fix_ms = fix_now;
          ++s_bad_dim_retries;
          if (s_bad_dim_retries >= 2) {
            s_bad_dim_retries = 0;
            Serial.printf("[roi] frame still %dx%d after ROI re-apply -> recovering camera\n", fw, fh);
            camera_recover();
          } else {
            Serial.printf("[roi] frame is %dx%d, expected 320x240 -> re-applying ROI\n", fw, fh);
            apply_camera_roi(g_roi_zoom, g_roi_pan, g_roi_tilt);
          }
        }
        vTaskDelay(pdMS_TO_TICKS(20));
        continue;
      }
      s_bad_dim_retries = 0;
      if (work_fmt == PIXFORMAT_RGB565) {
        face_detector_detect_rgb565(work_buf, work_w, work_h, false);
      } else {
        face_detector_detect_jpeg(work_buf, work_len, false);
      }
      vTaskDelay(pdMS_TO_TICKS(face_detector_get_recommended_delay_ms()));
    } else {
      vTaskDelay(pdMS_TO_TICKS(10));
    }
  }
}

void init_async_pipeline() {
  ensure_cam_mutex();
  if (!g_latest_jpg_mutex) {
    g_latest_jpg_mutex = xSemaphoreCreateMutex();
  }
  if (!g_latest_jpg_buf) {
    g_latest_jpg_buf = static_cast<uint8_t *>(heap_caps_malloc(kMaxSharedJpgBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!g_latest_jpg_buf) {
      g_latest_jpg_buf = static_cast<uint8_t *>(malloc(kMaxSharedJpgBytes));
    }
  }
  static bool task_started = false;
  if (!task_started) {
    if (xTaskCreatePinnedToCore(face_detect_task, "face_detect_task", 12288, nullptr, 2, nullptr, 1) == pdPASS) {
      task_started = true;
      Serial.printf("[ai] face_detect_task started (free_int=%u)\n",
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    } else {
      unsigned free_int = (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
      log_e("Failed to create face_detect_task (free internal=%u)", free_int);
      Serial.printf("[ai] FAILED to create face_detect_task (free_int=%u)\n", free_int);
    }
  }
}

}  // namespace

void set_ai_pipeline_ready(bool ready) {
  g_ai_ready.store(ready);
}

bool apply_camera_roi(int zoom_level, int pan_pct, int tilt_pct) {
  int z = std::max(1, std::min(4, zoom_level));
  int pan = std::max(-100, std::min(100, pan_pct));
  int tilt = std::max(-100, std::min(100, tilt_pct));

  ensure_cam_mutex();
  bool locked = false;
  if (g_cam_mutex) {
    if (xSemaphoreTake(g_cam_mutex, pdMS_TO_TICKS(1500)) != pdTRUE) {
      Serial.println("[roi] mutex timeout, skipped");
      return false;
    }
    locked = true;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (!s) {
    if (locked) {
      xSemaphoreGive(g_cam_mutex);
    }
    return false;
  }

  int res = s->set_framesize(s, FRAMESIZE_QVGA);
  if (res == 0 && z > 1 && s->id.PID == OV3660_PID) {
    int winW = 1024;
    int winH = 768;
    if (z == 3) {
      winW = 640;
      winH = 480;
    } else if (z >= 4) {
      winW = 480;
      winH = 360;
    }
    int max_sx = 2048 - winW;
    int max_sy = 1536 - winH;
    int sx = ((max_sx * (pan + 100)) / 200) & ~3;
    int sy = ((max_sy * (tilt + 100)) / 200) & ~3;
    int ex = sx + winW + 31;
    int ey = sy + winH + 11;
    int tx = 2044;
    int ty = std::max(560, winH + 40);
    res = s->set_res_raw(s, sx, sy, ex, ey, 16, 6, tx, ty, 320, 240, true, false);
  }
  if (res == 0) {
    if (s->set_aec2) {
      s->set_aec2(s, 1);  // giữ Night Mode luôn bật sau khi đổi framesize/ROI
    }
    for (int i = 0; i < 2; ++i) {
      camera_fb_t *stale = esp_camera_fb_get();
      if (stale) {
        esp_camera_fb_return(stale);
      }
    }
  }

  if (locked) {
    xSemaphoreGive(g_cam_mutex);
  }

  if (res == 0) {
    g_roi_zoom = z;
    g_roi_pan = pan;
    g_roi_tilt = tilt;
  }
  Serial.printf("[roi] zoom=%d pan=%d tilt=%d (res=%d)\n", z, pan, tilt, res);
  return res == 0;
}

#if defined(LED_GPIO_NUM)
void enable_led(bool en) {  // Turn LED On or Off
  int duty = en ? led_duty : 0;
  if (en && isStreaming && (led_duty > CONFIG_LED_MAX_INTENSITY)) {
    duty = CONFIG_LED_MAX_INTENSITY;
  }
  ledcWrite(LED_GPIO_NUM, duty);
  //ledc_set_duty(CONFIG_LED_LEDC_SPEED_MODE, CONFIG_LED_LEDC_CHANNEL, duty);
  //ledc_update_duty(CONFIG_LED_LEDC_SPEED_MODE, CONFIG_LED_LEDC_CHANNEL);
  log_i("Set LED intensity to %d", duty);
}
#endif

static esp_err_t bmp_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
#if ARDUHAL_LOG_LEVEL >= ARDUHAL_LOG_LEVEL_INFO
  int64_t fr_start = esp_timer_get_time();
#endif
  fb = locked_fb_get();
  if (!fb) {
    log_e("Camera capture failed");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/x-windows-bmp");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.bmp");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char ts[32];
  // Cast to uint32_t is safe until year 2106.
  snprintf(ts, 32, "%" PRIu32 ".%06" PRIu32, (uint32_t)fb->timestamp.tv_sec, (uint32_t)fb->timestamp.tv_usec);
  httpd_resp_set_hdr(req, "X-Timestamp", (const char *)ts);

  uint8_t *buf = NULL;
  size_t buf_len = 0;
  bool converted = frame2bmp(fb, &buf, &buf_len);
  locked_fb_return(fb);
  if (!converted) {
    log_e("BMP Conversion failed");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  res = httpd_resp_send(req, (const char *)buf, buf_len);
  free(buf);
#if ARDUHAL_LOG_LEVEL >= ARDUHAL_LOG_LEVEL_INFO
  int64_t fr_end = esp_timer_get_time();
#endif
  log_i("BMP: %" PRId32 "ms, %" PRIu32 "B", (int32_t)((fr_end - fr_start) / 1000), (uint32_t)buf_len);
  return res;
}

static size_t jpg_encode_stream(void *arg, size_t index, const void *data, size_t len) {
  jpg_chunking_t *j = (jpg_chunking_t *)arg;
  if (!index) {
    j->len = 0;
  }
  if (httpd_resp_send_chunk(j->req, (const char *)data, len) != ESP_OK) {
    return 0;
  }
  j->len += len;
  return len;
}

static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
#if ARDUHAL_LOG_LEVEL >= ARDUHAL_LOG_LEVEL_INFO
  int64_t fr_start = esp_timer_get_time();
#endif

#if defined(LED_GPIO_NUM)
  enable_led(true);
  vTaskDelay(150 / portTICK_PERIOD_MS);  // The LED needs to be turned on ~150ms before the call to esp_camera_fb_get()
  fb = locked_fb_get();              // or it won't be visible in the frame. A better way to do this is needed.
  enable_led(false);
#else
  fb = locked_fb_get();
#endif

  if (!fb) {
    log_e("Camera capture failed");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");

  char ts[32];
  // Cast to uint32_t is safe until year 2106.
  snprintf(ts, 32, "%" PRIu32 ".%06" PRIu32, (uint32_t)fb->timestamp.tv_sec, (uint32_t)fb->timestamp.tv_usec);
  httpd_resp_set_hdr(req, "X-Timestamp", (const char *)ts);

  size_t fb_len = 0;
  if (fb->format == PIXFORMAT_RGB565) {
    size_t raw_len = fb->len;
    uint16_t w = fb->width;
    uint16_t h = fb->height;
    uint8_t *raw_copy = static_cast<uint8_t *>(heap_caps_malloc(raw_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!raw_copy) {
      raw_copy = static_cast<uint8_t *>(malloc(raw_len));
    }
    if (raw_copy) {
      memcpy(raw_copy, fb->buf, raw_len);
      locked_fb_return(fb);
      fb = NULL;

      if (detection_enabled.load()) {
        face_detector_detect_rgb565(raw_copy, w, h, true);
      }
      uint8_t *jpg_buf = NULL;
      size_t jpg_len = 0;
      if (fmt2jpg(raw_copy, raw_len, w, h, PIXFORMAT_RGB565, 80, &jpg_buf, &jpg_len) && jpg_buf && jpg_len > 0) {
        fb_len = jpg_len;
        res = httpd_resp_send(req, (const char *)jpg_buf, jpg_len);
        free(jpg_buf);
      } else {
        if (jpg_buf) {
          free(jpg_buf);
        }
        httpd_resp_send_500(req);
        res = ESP_FAIL;
      }
      free(raw_copy);
    } else {
      jpg_chunking_t jchunk = {req, 0};
      res = frame2jpg_cb(fb, 80, jpg_encode_stream, &jchunk) ? ESP_OK : ESP_FAIL;
      httpd_resp_send_chunk(req, NULL, 0);
      fb_len = jchunk.len;
      locked_fb_return(fb);
      fb = NULL;
    }
  } else if (fb->format == PIXFORMAT_JPEG) {
    uint8_t *raw_copy = static_cast<uint8_t *>(heap_caps_malloc(fb->len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!raw_copy) {
      raw_copy = static_cast<uint8_t *>(malloc(fb->len));
    }
    size_t raw_len = fb->len;
    if (raw_copy) {
      memcpy(raw_copy, fb->buf, raw_len);
      locked_fb_return(fb);
      fb = NULL;

      uint8_t *annotated_buf = NULL;
      size_t annotated_len = 0;
      if (detection_enabled.load()) {
        face_detector_detect_jpeg(raw_copy, raw_len, true, &annotated_buf, &annotated_len);
      }
      if (annotated_buf && annotated_len > 0) {
        fb_len = annotated_len;
        res = httpd_resp_send(req, (const char *)annotated_buf, annotated_len);
        free(annotated_buf);
      } else {
        fb_len = raw_len;
        res = httpd_resp_send(req, (const char *)raw_copy, raw_len);
      }
      free(raw_copy);
    } else {
      fb_len = fb->len;
      res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
      locked_fb_return(fb);
      fb = NULL;
    }
  } else {
    jpg_chunking_t jchunk = {req, 0};
    res = frame2jpg_cb(fb, 80, jpg_encode_stream, &jchunk) ? ESP_OK : ESP_FAIL;
    httpd_resp_send_chunk(req, NULL, 0);
    fb_len = jchunk.len;
    locked_fb_return(fb);
    fb = NULL;
  }
#if ARDUHAL_LOG_LEVEL >= ARDUHAL_LOG_LEVEL_INFO
  int64_t fr_end = esp_timer_get_time();
  log_i("JPG: %" PRIu32 "B %" PRId32 " ms", (uint32_t)fb_len, (int32_t)((fr_end - fr_start) / 1000));
#else
  (void)fb_len;
#endif
  return res;
}

static esp_err_t stream_handler(httpd_req_t *req) {
  uint32_t my_gen = g_stream_gen.fetch_add(1) + 1;
  Serial.printf("[stream] Client connected (gen=%u, free_int=%u, largest=%u)\n",
                (unsigned)my_gen,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));

  constexpr size_t kStreamHdrReserve = 256;
  uint8_t *stream_frame_buf = static_cast<uint8_t *>(
    heap_caps_malloc(kMaxSharedJpgBytes + kStreamHdrReserve, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
  );
  if (!stream_frame_buf) {
    stream_frame_buf = static_cast<uint8_t *>(malloc(kMaxSharedJpgBytes + kStreamHdrReserve));
  }
  uint8_t *raw_stream_buf = static_cast<uint8_t *>(
    heap_caps_malloc(kMaxWorkFrameBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
  );
  if (!raw_stream_buf) {
    raw_stream_buf = static_cast<uint8_t *>(malloc(kMaxWorkFrameBytes));
  }

  camera_fb_t *fb = NULL;
  struct timeval _timestamp;
  esp_err_t res = ESP_OK;
  size_t _jpg_buf_len = 0;
  uint8_t *_jpg_buf = NULL;
  uint8_t *conv_buf = NULL;
  char part_buf[128];

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res == ESP_OK) {
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_hdr(req, "Connection", "close");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0");
    httpd_resp_set_hdr(req, "X-Framerate", "15");
  }

#if defined(LED_GPIO_NUM)
  isStreaming = true;
  enable_led(true);
#endif
  g_stream_active.store(true);

  int consecutive_fb_fail = 0;
  while (res == ESP_OK && my_gen == g_stream_gen.load()) {
    _jpg_buf = NULL;
    _jpg_buf_len = 0;
    conv_buf = NULL;
    bool sent_single_chunk = false;

    fb = locked_fb_get();
    if (!fb) {
      ++consecutive_fb_fail;
      Serial.printf("[stream] Camera capture failed (%d/10)\n", consecutive_fb_fail);
      if (consecutive_fb_fail >= 10) {
        res = ESP_FAIL;
        break;
      }
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }
    consecutive_fb_fail = 0;

    if (fb->format == PIXFORMAT_JPEG && fb->len == 0) {
      locked_fb_return(fb);
      fb = NULL;
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    _timestamp.tv_sec = fb->timestamp.tv_sec;
    _timestamp.tv_usec = fb->timestamp.tv_usec;

    if (fb->format == PIXFORMAT_JPEG) {
      if (stream_frame_buf && fb->len > 0 && fb->len <= kMaxSharedJpgBytes) {
        size_t blen = strlen(_STREAM_BOUNDARY);
        int hlen_i = snprintf(
          reinterpret_cast<char *>(stream_frame_buf + blen),
          kStreamHdrReserve - blen,
          _STREAM_PART,
          static_cast<unsigned>(fb->len),
          static_cast<int>(_timestamp.tv_sec),
          static_cast<int>(_timestamp.tv_usec)
        );
        if (hlen_i > 0 && blen + static_cast<size_t>(hlen_i) < kStreamHdrReserve) {
          size_t hdr_len = blen + static_cast<size_t>(hlen_i);
          size_t total_len = hdr_len + fb->len;
          memcpy(stream_frame_buf, _STREAM_BOUNDARY, blen);
          memcpy(stream_frame_buf + hdr_len, fb->buf, fb->len);
          locked_fb_return(fb);
          fb = NULL;
          res = httpd_resp_send_chunk(req, reinterpret_cast<const char *>(stream_frame_buf), total_len);
          sent_single_chunk = true;
        } else {
          _jpg_buf = fb->buf;
          _jpg_buf_len = fb->len;
        }
      } else {
        _jpg_buf = fb->buf;
        _jpg_buf_len = fb->len;
      }
    } else {
      bool jpeg_converted = false;
      if (fb->format == PIXFORMAT_RGB565 && raw_stream_buf && fb->len > 0 && fb->len <= kMaxWorkFrameBytes) {
        size_t raw_len = fb->len;
        uint16_t w = fb->width;
        uint16_t h = fb->height;
        memcpy(raw_stream_buf, fb->buf, raw_len);
        locked_fb_return(fb);
        fb = NULL;
        jpeg_converted = fmt2jpg(raw_stream_buf, raw_len, w, h, PIXFORMAT_RGB565, 65, &conv_buf, &_jpg_buf_len);
      } else {
        jpeg_converted = frame2jpg(fb, 65, &conv_buf, &_jpg_buf_len);
        locked_fb_return(fb);
        fb = NULL;
      }
      if (!jpeg_converted || !conv_buf) {
        if (conv_buf) {
          free(conv_buf);
          conv_buf = NULL;
        }
        res = ESP_FAIL;
      } else if (stream_frame_buf && _jpg_buf_len > 0 && _jpg_buf_len <= kMaxSharedJpgBytes) {
        size_t blen = strlen(_STREAM_BOUNDARY);
        int hlen_i = snprintf(
          reinterpret_cast<char *>(stream_frame_buf + blen),
          kStreamHdrReserve - blen,
          _STREAM_PART,
          static_cast<unsigned>(_jpg_buf_len),
          static_cast<int>(_timestamp.tv_sec),
          static_cast<int>(_timestamp.tv_usec)
        );
        if (hlen_i > 0 && blen + static_cast<size_t>(hlen_i) < kStreamHdrReserve) {
          size_t hdr_len = blen + static_cast<size_t>(hlen_i);
          size_t total_len = hdr_len + _jpg_buf_len;
          memcpy(stream_frame_buf, _STREAM_BOUNDARY, blen);
          memcpy(stream_frame_buf + hdr_len, conv_buf, _jpg_buf_len);
          res = httpd_resp_send_chunk(req, reinterpret_cast<const char *>(stream_frame_buf), total_len);
          sent_single_chunk = true;
        } else {
          _jpg_buf = conv_buf;
        }
      } else {
        _jpg_buf = conv_buf;
      }
    }

    if (res == ESP_OK && !sent_single_chunk) {
      res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
      if (res == ESP_OK) {
        size_t hlen = snprintf(
          part_buf,
          sizeof(part_buf),
          _STREAM_PART,
          static_cast<unsigned>(_jpg_buf_len),
          static_cast<int>(_timestamp.tv_sec),
          static_cast<int>(_timestamp.tv_usec)
        );
        res = httpd_resp_send_chunk(req, part_buf, hlen);
      }
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
      }
    }

    if (fb) {
      locked_fb_return(fb);
      fb = NULL;
    }
    if (conv_buf) {
      free(conv_buf);
      conv_buf = NULL;
    }
    _jpg_buf = NULL;
    vTaskDelay(pdMS_TO_TICKS(45));
  }

  if (res == ESP_OK) {
    httpd_resp_send_chunk(req, NULL, 0);
  }
  if (raw_stream_buf) {
    free(raw_stream_buf);
  }
  if (stream_frame_buf) {
    free(stream_frame_buf);
  }
  if (my_gen == g_stream_gen.load()) {
    g_stream_active.store(false);
#if defined(LED_GPIO_NUM)
    isStreaming = false;
    enable_led(false);
#endif
  }

  Serial.printf("[stream] Client disconnected (gen=%u, res=0x%x)\n", (unsigned)my_gen, (unsigned)res);
  return ESP_FAIL;
}

static esp_err_t parse_get(httpd_req_t *req, char **obuf) {
  char *buf = NULL;
  size_t buf_len = 0;

  buf_len = httpd_req_get_url_query_len(req) + 1;
  if (buf_len > 1) {
    buf = (char *)malloc(buf_len);
    if (!buf) {
      httpd_resp_send_500(req);
      return ESP_FAIL;
    }
    if (httpd_req_get_url_query_str(req, buf, buf_len) == ESP_OK) {
      *obuf = buf;
      return ESP_OK;
    }
    free(buf);
  }
  httpd_resp_send_404(req);
  return ESP_FAIL;
}

static esp_err_t cmd_handler(httpd_req_t *req) {
  char *buf = NULL;
  char variable[32];
  char value[32];

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "var", variable, sizeof(variable)) != ESP_OK || httpd_query_key_value(buf, "val", value, sizeof(value)) != ESP_OK) {
    free(buf);
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  free(buf);

  int val = atoi(value);
  log_i("%s = %d", variable, val);
  sensor_t *s = esp_camera_sensor_get();
  int res = 0;

  if (!strcmp(variable, "framesize")) {
    if (s->pixformat == PIXFORMAT_JPEG || s->pixformat == PIXFORMAT_RGB565) {
      framesize_t target = (val > FRAMESIZE_QVGA) ? FRAMESIZE_QVGA : (framesize_t)val;
      res = s->set_framesize(s, target);
    }
  } else if (!strcmp(variable, "quality")) {
    res = s->set_quality(s, val);
  } else if (!strcmp(variable, "contrast")) {
    res = s->set_contrast(s, val);
  } else if (!strcmp(variable, "brightness")) {
    res = s->set_brightness(s, val);
  } else if (!strcmp(variable, "saturation")) {
    res = s->set_saturation(s, val);
  } else if (!strcmp(variable, "gainceiling")) {
    res = s->set_gainceiling(s, (gainceiling_t)val);
  } else if (!strcmp(variable, "colorbar")) {
    res = s->set_colorbar(s, val);
  } else if (!strcmp(variable, "awb")) {
    res = s->set_whitebal(s, val);
  } else if (!strcmp(variable, "agc")) {
    res = s->set_gain_ctrl(s, val);
  } else if (!strcmp(variable, "aec")) {
    res = s->set_exposure_ctrl(s, val);
  } else if (!strcmp(variable, "hmirror")) {
    res = s->set_hmirror(s, val);
  } else if (!strcmp(variable, "vflip")) {
    res = s->set_vflip(s, val);
  } else if (!strcmp(variable, "awb_gain")) {
    res = s->set_awb_gain(s, val);
  } else if (!strcmp(variable, "agc_gain")) {
    res = s->set_agc_gain(s, val);
  } else if (!strcmp(variable, "aec_value")) {
    res = s->set_aec_value(s, val);
  } else if (!strcmp(variable, "aec2")) {
    res = s->set_aec2(s, val);
  } else if (!strcmp(variable, "dcw")) {
    res = s->set_dcw(s, val);
  } else if (!strcmp(variable, "bpc")) {
    res = s->set_bpc(s, val);
  } else if (!strcmp(variable, "wpc")) {
    res = s->set_wpc(s, val);
  } else if (!strcmp(variable, "raw_gma")) {
    res = s->set_raw_gma(s, val);
  } else if (!strcmp(variable, "lenc")) {
    res = s->set_lenc(s, val);
  } else if (!strcmp(variable, "special_effect")) {
    res = s->set_special_effect(s, val);
  } else if (!strcmp(variable, "wb_mode")) {
    res = s->set_wb_mode(s, val);
  } else if (!strcmp(variable, "ae_level")) {
    res = s->set_ae_level(s, val);
  } else if (!strcmp(variable, "face_detect")) {
    detection_enabled.store(val ? 1 : 0);
    g_detect_pause_until_ms.store(0);
  } else if (!strcmp(variable, "detect_pause_ms")) {
    int clamped = std::max(0, std::min(120000, val));
    g_detect_pause_until_ms.store(clamped > 0 ? (esp_timer_get_time() / 1000 + clamped) : 0);
  } else if (!strcmp(variable, "tg_test")) {
    res = telegram_notify_send_test() ? 0 : -1;
  } else if (!strcmp(variable, "det_thr")) {
    face_detector_set_threshold(static_cast<float>(val) / 100.0f);
  } else if (!strcmp(variable, "rec_enable")) {
    face_detector_set_rec_enabled(val != 0);
  } else if (!strcmp(variable, "rec_thr")) {
    face_detector_set_rec_threshold(static_cast<float>(val) / 100.0f);
  } else if (!strcmp(variable, "roi_zoom")) {
    res = apply_camera_roi(val, g_roi_pan, g_roi_tilt) ? 0 : -1;
  } else if (!strcmp(variable, "roi_pan")) {
    res = apply_camera_roi(g_roi_zoom, val, g_roi_tilt) ? 0 : -1;
  } else if (!strcmp(variable, "roi_tilt")) {
    res = apply_camera_roi(g_roi_zoom, g_roi_pan, val) ? 0 : -1;
  }
#if defined(LED_GPIO_NUM)
  else if (!strcmp(variable, "led_intensity")) {
    led_duty = val;
    if (isStreaming) {
      enable_led(true);
    }
  }
#endif
  else {
    log_i("Unknown command: %s", variable);
    res = -1;
  }

  Serial.printf("[cmd] %s=%d (res=%d)\n", variable, val, res);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Connection", "close");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  if (res < 0) {
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, "{\"ok\":true}", 11);
}

static void append_fmt(char *&p, char *end, const char *fmt, ...) {
  if (!p || p >= end) {
    return;
  }
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(p, end - p, fmt, args);
  va_end(args);
  if (n > 0) {
    p = (p + n < end) ? (p + n) : (end - 1);
  }
}

static esp_err_t status_handler(httpd_req_t *req) {
  sensor_t *s = esp_camera_sensor_get();
  char *p = g_http_json_buf;
  char *end = g_http_json_buf + sizeof(g_http_json_buf) - 2;
  *p++ = '{';

  append_fmt(p, end, "\"xclk\":%u,", s->xclk_freq_hz / 1000000);
  append_fmt(p, end, "\"pixformat\":%u,", s->pixformat);
  append_fmt(p, end, "\"framesize\":%u,", s->status.framesize);
  append_fmt(p, end, "\"quality\":%u,", s->status.quality);
  append_fmt(p, end, "\"brightness\":%d,", s->status.brightness);
  append_fmt(p, end, "\"contrast\":%d,", s->status.contrast);
  append_fmt(p, end, "\"saturation\":%d,", s->status.saturation);
  append_fmt(p, end, "\"sharpness\":%d,", s->status.sharpness);
  append_fmt(p, end, "\"special_effect\":%u,", s->status.special_effect);
  append_fmt(p, end, "\"wb_mode\":%u,", s->status.wb_mode);
  append_fmt(p, end, "\"awb\":%u,", s->status.awb);
  append_fmt(p, end, "\"awb_gain\":%u,", s->status.awb_gain);
  append_fmt(p, end, "\"aec\":%u,", s->status.aec);
  append_fmt(p, end, "\"aec2\":%u,", s->status.aec2);
  append_fmt(p, end, "\"ae_level\":%d,", s->status.ae_level);
  append_fmt(p, end, "\"aec_value\":%u,", s->status.aec_value);
  append_fmt(p, end, "\"agc\":%u,", s->status.agc);
  append_fmt(p, end, "\"agc_gain\":%u,", s->status.agc_gain);
  append_fmt(p, end, "\"gainceiling\":%u,", s->status.gainceiling);
  append_fmt(p, end, "\"bpc\":%u,", s->status.bpc);
  append_fmt(p, end, "\"wpc\":%u,", s->status.wpc);
  append_fmt(p, end, "\"raw_gma\":%u,", s->status.raw_gma);
  append_fmt(p, end, "\"lenc\":%u,", s->status.lenc);
  append_fmt(p, end, "\"hmirror\":%u,", s->status.hmirror);
  append_fmt(p, end, "\"vflip\":%u,", s->status.vflip);
  append_fmt(p, end, "\"dcw\":%u,", s->status.dcw);
  append_fmt(p, end, "\"colorbar\":%u,", s->status.colorbar);
  append_fmt(p, end, "\"face_detect\":%d,", static_cast<int>(detection_enabled.load()));
  append_fmt(p, end, "\"det_thr\":%d,", face_detector_get_threshold_pct());
  append_fmt(p, end, "\"rec_enable\":%d,", face_detector_get_rec_enabled() ? 1 : 0);
  append_fmt(p, end, "\"rec_thr\":%d,", face_detector_get_rec_threshold_pct());
  append_fmt(p, end, "\"headless\":1,");
  append_fmt(p, end, "\"roi_zoom\":%d,", g_roi_zoom);
  append_fmt(p, end, "\"roi_pan\":%d,", g_roi_pan);
  append_fmt(p, end, "\"roi_tilt\":%d", g_roi_tilt);
#if defined(LED_GPIO_NUM)
  append_fmt(p, end, ",\"led_intensity\":%u", led_duty);
#else
  append_fmt(p, end, ",\"led_intensity\":%d", -1);
#endif
  *p++ = '}';
  *p = 0;
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Connection", "close");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, g_http_json_buf, p - g_http_json_buf);
}

static esp_err_t xclk_handler(httpd_req_t *req) {
  char *buf = NULL;
  char _xclk[32];

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "xclk", _xclk, sizeof(_xclk)) != ESP_OK) {
    free(buf);
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  free(buf);

  int xclk = atoi(_xclk);
  log_i("Set XCLK: %d MHz", xclk);

  sensor_t *s = esp_camera_sensor_get();
  int res = s->set_xclk(s, LEDC_TIMER_0, xclk);
  if (res) {
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, NULL, 0);
}

static esp_err_t reg_handler(httpd_req_t *req) {
  char *buf = NULL;
  char _reg[32];
  char _mask[32];
  char _val[32];

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "reg", _reg, sizeof(_reg)) != ESP_OK || httpd_query_key_value(buf, "mask", _mask, sizeof(_mask)) != ESP_OK
      || httpd_query_key_value(buf, "val", _val, sizeof(_val)) != ESP_OK) {
    free(buf);
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  free(buf);

  int reg = atoi(_reg);
  int mask = atoi(_mask);
  int val = atoi(_val);
  log_i("Set Register: reg: 0x%02x, mask: 0x%02x, value: 0x%02x", reg, mask, val);

  sensor_t *s = esp_camera_sensor_get();
  int res = s->set_reg(s, reg, mask, val);
  if (res) {
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, NULL, 0);
}

static esp_err_t greg_handler(httpd_req_t *req) {
  char *buf = NULL;
  char _reg[32];
  char _mask[32];

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "reg", _reg, sizeof(_reg)) != ESP_OK || httpd_query_key_value(buf, "mask", _mask, sizeof(_mask)) != ESP_OK) {
    free(buf);
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  free(buf);

  int reg = atoi(_reg);
  int mask = atoi(_mask);
  sensor_t *s = esp_camera_sensor_get();
  int res = s->get_reg(s, reg, mask);
  if (res < 0) {
    return httpd_resp_send_500(req);
  }
  log_i("Get Register: reg: 0x%02x, mask: 0x%02x, value: 0x%02x", reg, mask, res);

  char buffer[20];
  const char *val = itoa(res, buffer, 10);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, val, strlen(val));
}

static int parse_get_var(char *buf, const char *key, int def) {
  char _int[16];
  if (httpd_query_key_value(buf, key, _int, sizeof(_int)) != ESP_OK) {
    return def;
  }
  return atoi(_int);
}

static esp_err_t pll_handler(httpd_req_t *req) {
  char *buf = NULL;

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }

  int bypass = parse_get_var(buf, "bypass", 0);
  int mul = parse_get_var(buf, "mul", 0);
  int sys = parse_get_var(buf, "sys", 0);
  int root = parse_get_var(buf, "root", 0);
  int pre = parse_get_var(buf, "pre", 0);
  int seld5 = parse_get_var(buf, "seld5", 0);
  int pclken = parse_get_var(buf, "pclken", 0);
  int pclk = parse_get_var(buf, "pclk", 0);
  free(buf);

  log_i("Set Pll: bypass: %d, mul: %d, sys: %d, root: %d, pre: %d, seld5: %d, pclken: %d, pclk: %d", bypass, mul, sys, root, pre, seld5, pclken, pclk);
  sensor_t *s = esp_camera_sensor_get();
  int res = s->set_pll(s, bypass, mul, sys, root, pre, seld5, pclken, pclk);
  if (res) {
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, NULL, 0);
}

static esp_err_t win_handler(httpd_req_t *req) {
  char *buf = NULL;

  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }

  int startX = parse_get_var(buf, "sx", 0);
  int startY = parse_get_var(buf, "sy", 0);
  int endX = parse_get_var(buf, "ex", 0);
  int endY = parse_get_var(buf, "ey", 0);
  int offsetX = parse_get_var(buf, "offx", 0);
  int offsetY = parse_get_var(buf, "offy", 0);
  int totalX = parse_get_var(buf, "tx", 0);
  int totalY = parse_get_var(buf, "ty", 0);  // codespell:ignore totaly
  int outputX = parse_get_var(buf, "ox", 0);
  int outputY = parse_get_var(buf, "oy", 0);
  bool scale = parse_get_var(buf, "scale", 0) == 1;
  bool binning = parse_get_var(buf, "binning", 0) == 1;
  free(buf);

  log_i(
    "Set Window: Start: %d %d, End: %d %d, Offset: %d %d, Total: %d %d, Output: %d %d, Scale: %u, Binning: %u", startX, startY, endX, endY, offsetX, offsetY,
    totalX, totalY, outputX, outputY, scale, binning  // codespell:ignore totaly
  );
  sensor_t *s = esp_camera_sensor_get();
  int res = s->set_res_raw(s, startX, startY, endX, endY, offsetX, offsetY, totalX, totalY, outputX, outputY, scale, binning);  // codespell:ignore totaly
  if (res) {
    return httpd_resp_send_500(req);
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, NULL, 0);
}

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    if (s->id.PID == OV3660_PID) {
      return httpd_resp_send(req, (const char *)index_ov3660_html_gz, index_ov3660_html_gz_len);
    } else if (s->id.PID == OV5640_PID) {
      return httpd_resp_send(req, (const char *)index_ov5640_html_gz, index_ov5640_html_gz_len);
    } else {
      return httpd_resp_send(req, (const char *)index_ov2640_html_gz, index_ov2640_html_gz_len);
    }
  } else {
    log_e("Camera sensor not found");
    return httpd_resp_send_500(req);
  }
}

static void url_decode_in_place(char *s) {
  if (!s) {
    return;
  }
  char *dst = s;
  for (const char *src = s; *src; ++src) {
    if (*src == '+') {
      *dst++ = ' ';
    } else if (*src == '%' && src[1] && src[2]) {
      char hex[3] = {src[1], src[2], '\0'};
      char *endp = nullptr;
      long code = strtol(hex, &endp, 16);
      if (endp == hex + 2) {
        *dst++ = static_cast<char>(code);
        src += 2;
      } else {
        *dst++ = *src;
      }
    } else {
      *dst++ = *src;
    }
  }
  *dst = '\0';
}

static esp_err_t send_json_response(httpd_req_t *req, const char *json) {
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Connection", "close");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t face_handler(httpd_req_t *req) {
  face_detector_get_json(g_http_json_buf, sizeof(g_http_json_buf), is_detection_active());
  return send_json_response(req, g_http_json_buf);
}

static esp_err_t face_enroll_handler(httpd_req_t *req) {
  char *buf = nullptr;
  char name[64] = {0};
  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "name", name, sizeof(name)) != ESP_OK) {
    free(buf);
    return send_json_response(req, "{\"ok\":false,\"error\":\"missing_name\"}");
  }
  free(buf);
  url_decode_in_place(name);

  face_detector_request_enroll(name, g_http_json_buf, sizeof(g_http_json_buf), 3500);
  return send_json_response(req, g_http_json_buf);
}

static esp_err_t face_list_handler(httpd_req_t *req) {
  face_detector_get_enrolled_json(g_http_json_buf, sizeof(g_http_json_buf));
  return send_json_response(req, g_http_json_buf);
}

static esp_err_t face_delete_handler(httpd_req_t *req) {
  char *buf = nullptr;
  char name[64] = {0};
  if (parse_get(req, &buf) != ESP_OK) {
    return ESP_FAIL;
  }
  if (httpd_query_key_value(buf, "name", name, sizeof(name)) != ESP_OK) {
    free(buf);
    return send_json_response(req, "{\"ok\":false,\"error\":\"missing_name\"}");
  }
  free(buf);
  url_decode_in_place(name);

  int deleted = face_detector_delete_person(name);
  char json_response[96];
  snprintf(json_response, sizeof(json_response), "{\"ok\":true,\"deleted\":%d}", deleted);
  return send_json_response(req, json_response);
}

static esp_err_t face_clear_handler(httpd_req_t *req) {
  bool ok = face_detector_clear_enrolled();
  return send_json_response(req, ok ? "{\"ok\":true}" : "{\"ok\":false}");
}

static esp_err_t face_events_handler(httpd_req_t *req) {
  face_detector_get_events_json(g_http_json_buf, sizeof(g_http_json_buf));
  return send_json_response(req, g_http_json_buf);
}

static esp_err_t face_events_clear_handler(httpd_req_t *req) {
  face_detector_clear_events();
  return send_json_response(req, "{\"ok\":true}");
}

static esp_err_t stream_stop_handler(httpd_req_t *req) {
  g_stream_gen.fetch_add(1);
  return send_json_response(req, "{\"ok\":true}");
}

void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.max_uri_handlers = 20;
  config.max_open_sockets = 4;
  config.stack_size = 5120;
  config.core_id = 1;
  config.task_priority = tskIDLE_PRIORITY + 6;
  config.lru_purge_enable = true;
  config.send_wait_timeout = 5;
  config.recv_wait_timeout = 5;

  httpd_uri_t index_uri = {
    .uri = "/",
    .method = HTTP_GET,
    .handler = index_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t status_uri = {
    .uri = "/status",
    .method = HTTP_GET,
    .handler = status_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t cmd_uri = {
    .uri = "/control",
    .method = HTTP_GET,
    .handler = cmd_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t capture_uri = {
    .uri = "/capture",
    .method = HTTP_GET,
    .handler = capture_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t stream_uri = {
    .uri = "/stream",
    .method = HTTP_GET,
    .handler = stream_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t bmp_uri = {
    .uri = "/bmp",
    .method = HTTP_GET,
    .handler = bmp_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t xclk_uri = {
    .uri = "/xclk",
    .method = HTTP_GET,
    .handler = xclk_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t reg_uri = {
    .uri = "/reg",
    .method = HTTP_GET,
    .handler = reg_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t greg_uri = {
    .uri = "/greg",
    .method = HTTP_GET,
    .handler = greg_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t pll_uri = {
    .uri = "/pll",
    .method = HTTP_GET,
    .handler = pll_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t win_uri = {
    .uri = "/resolution",
    .method = HTTP_GET,
    .handler = win_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_uri = {
    .uri = "/face",
    .method = HTTP_GET,
    .handler = face_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_enroll_uri = {
    .uri = "/face/enroll",
    .method = HTTP_GET,
    .handler = face_enroll_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_list_uri = {
    .uri = "/face/list",
    .method = HTTP_GET,
    .handler = face_list_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_delete_uri = {
    .uri = "/face/delete",
    .method = HTTP_GET,
    .handler = face_delete_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_clear_uri = {
    .uri = "/face/clear",
    .method = HTTP_GET,
    .handler = face_clear_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_events_uri = {
    .uri = "/face/events",
    .method = HTTP_GET,
    .handler = face_events_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t face_events_clear_uri = {
    .uri = "/face/events/clear",
    .method = HTTP_GET,
    .handler = face_events_clear_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  httpd_uri_t stream_stop_uri = {
    .uri = "/stream/stop",
    .method = HTTP_GET,
    .handler = stream_stop_handler,
    .user_ctx = NULL
#ifdef CONFIG_HTTPD_WS_SUPPORT
    ,
    .is_websocket = false,
    .handle_ws_control_frames = false,
    .supported_subprotocol = NULL
#endif
  };

  log_i("Starting web server on port: '%u'", config.server_port);
  esp_err_t cam_srv_err = httpd_start(&camera_httpd, &config);
  if (cam_srv_err == ESP_OK) {
    httpd_register_uri_handler(camera_httpd, &index_uri);
    httpd_register_uri_handler(camera_httpd, &cmd_uri);
    httpd_register_uri_handler(camera_httpd, &status_uri);
    httpd_register_uri_handler(camera_httpd, &capture_uri);
    httpd_register_uri_handler(camera_httpd, &bmp_uri);

    httpd_register_uri_handler(camera_httpd, &xclk_uri);
    httpd_register_uri_handler(camera_httpd, &reg_uri);
    httpd_register_uri_handler(camera_httpd, &greg_uri);
    httpd_register_uri_handler(camera_httpd, &pll_uri);
    httpd_register_uri_handler(camera_httpd, &win_uri);
    httpd_register_uri_handler(camera_httpd, &face_uri);
    httpd_register_uri_handler(camera_httpd, &face_enroll_uri);
    httpd_register_uri_handler(camera_httpd, &face_list_uri);
    httpd_register_uri_handler(camera_httpd, &face_delete_uri);
    httpd_register_uri_handler(camera_httpd, &face_clear_uri);
    httpd_register_uri_handler(camera_httpd, &face_events_uri);
    httpd_register_uri_handler(camera_httpd, &face_events_clear_uri);
    httpd_register_uri_handler(camera_httpd, &stream_stop_uri);
    Serial.printf("[httpd] Port %u started\n", config.server_port);
  } else {
    unsigned free_int = (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    log_e("Failed to start camera_httpd: 0x%x", cam_srv_err);
    Serial.printf("[httpd] FAILED port %u: 0x%x (free_int=%u)\n", config.server_port, (unsigned)cam_srv_err, free_int);
  }

  config.server_port += 1;
  config.ctrl_port += 1;
  config.max_uri_handlers = 2;
  config.max_open_sockets = 2;
  config.stack_size = 5120;
  config.core_id = 1;
  config.task_priority = tskIDLE_PRIORITY + 5;
  config.lru_purge_enable = true;
  config.send_wait_timeout = 4;
  config.recv_wait_timeout = 5;
  log_i("Starting stream server on port: '%u'", config.server_port);
  esp_err_t stream_srv_err = httpd_start(&stream_httpd, &config);
  if (stream_srv_err == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.printf("[httpd] Stream port %u started (MJPEG)\n", config.server_port);
  } else {
    unsigned free_int = (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    unsigned largest = (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
    log_e("Failed to start stream_httpd: 0x%x (free internal=%u)", stream_srv_err, free_int);
    Serial.printf("[httpd] FAILED stream port %u: 0x%x (free_int=%u, largest=%u)\n",
                  config.server_port,
                  (unsigned)stream_srv_err,
                  free_int,
                  largest);
  }

  init_async_pipeline();
}

void setupLedFlash() {
#if defined(LED_GPIO_NUM)
  ledcAttach(LED_GPIO_NUM, 5000, 8);
#else
  log_i("LED flash is disabled -> LED_GPIO_NUM undefined");
#endif
}

#include <Arduino.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include <SPIFFS.h>
#include <WiFi.h>

// ===========================
// Select camera model in board_config.h
// ===========================
#include "board_config.h"
#include "telegram_notify.h"

// ===========================
// Enter your WiFi credentials
// ===========================
const char *ssid = "AM-PGD";
const char *password = "AMgd@2023";

void startCameraServer();
void setupLedFlash();
bool face_detector_init();
bool apply_camera_roi(int zoom_level, int pan_pct, int tilt_pct);
void set_ai_pipeline_ready(bool ready);

bool init_camera_hw(bool do_deinit = false) {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 12000000;
  config.frame_size = FRAMESIZE_QVGA;
  config.pixel_format = PIXFORMAT_RGB565;  // Direct RGB565 320x240 for zero-decode AI inference
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.jpeg_quality = 14;
  config.fb_count = psramFound() ? 3 : 1;

#if defined(CAMERA_MODEL_ESP_EYE)
  pinMode(13, INPUT_PULLUP);
  pinMode(14, INPUT_PULLUP);
#endif

  // camera init
  if (do_deinit) {
    esp_camera_deinit();  // dùng khi phục hồi camera sau lúc đã init
  }
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  // initial sensors are flipped vertically and colors are a bit saturated
  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 0);        // always disable vertical flip
    s->set_brightness(s, 1);   // up the brightness just a bit
    s->set_saturation(s, -2);  // lower the saturation
    if (s->set_aec2) {
      s->set_aec2(s, 1);       // always enable Night Mode
    }
  }

#if defined(CAMERA_MODEL_M5STACK_WIDE) || defined(CAMERA_MODEL_M5STACK_ESP32CAM)
  s->set_vflip(s, 1);
  s->set_hmirror(s, 1);
#endif

#if defined(CAMERA_MODEL_ESP32S3_EYE)
  s->set_vflip(s, 0);
#endif
  if (s->set_aec2) {
    s->set_aec2(s, 1);
  }
  return true;
}

// Được app_httpd.cpp gọi khi camera ngừng trả frame (treo): init lại toàn bộ.
bool camera_reinit_hw() {
  return init_camera_hw(true);
}

void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(true);
  Serial.println();

  if (!init_camera_hw()) {
    return;
  }
  // Default 1x full-FOV QVGA 320x240 for wider coverage
  if (!apply_camera_roi(1, 0, 0)) {
    Serial.println("[roi] boot apply failed, retrying after camera re-init");
    if (init_camera_hw(true)) {
      apply_camera_roi(1, 0, 0);
    }
  }

// Setup LED FLash if LED pin is defined in camera_pins.h
#if defined(LED_GPIO_NUM)
  setupLedFlash();
#endif

  WiFi.begin(ssid, password);
  WiFi.setSleep(false);

  Serial.print("WiFi connecting");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("");
  Serial.println("WiFi connected");

  if (!SPIFFS.begin(true, "/spiffs")) {
    Serial.println("SPIFFS mount failed");
  }
  startCameraServer();
  bool det_ok = face_detector_init();
  Serial.printf("[ai] face_detector_init -> %s\n", det_ok ? "OK" : "FAILED");
  set_ai_pipeline_ready(det_ok);
  telegram_notify_init();
  Serial.printf("Free internal heap: %u B (largest=%u B), Free PSRAM: %u B\n",
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                (unsigned)ESP.getFreePsram());

  Serial.println("RGB565-ROI Direct mode (OV3660 RGB565 1x 320x240 + ESPDet 224 + MNP + MFN_S8_V1)");
  Serial.print("Control/Events API: 'http://");
  Serial.print(WiFi.localIP());
  Serial.println("'");
}

void loop() {
  // Do nothing. Everything is done in another task by the web server
  delay(10000);
}

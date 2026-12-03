#include "telegram_notify.h"
#include "telegram_config.h"

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <string.h>
#include <time.h>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

namespace {

constexpr size_t kMsgMax = 192;
constexpr size_t kCooldownSlots = 8;
constexpr uint32_t kMinGapMs = 1500;  // Telegram: ~1 tin/giây/chat

struct TgMsg {
  char text[kMsgMax];
};

struct CooldownSlot {
  char key[32];
  int64_t last_ms;
};

QueueHandle_t g_queue = nullptr;
bool g_started = false;
CooldownSlot g_slots[kCooldownSlots];
int g_unknown_hits = 0;
int64_t g_unknown_last_ms = 0;

int64_t now_ms() {
  return esp_timer_get_time() / 1000;
}

bool configured() {
  return strlen(TELEGRAM_BOT_TOKEN) > 10 && strlen(TELEGRAM_CHAT_ID) > 0;
}

void format_time(char *out, size_t n) {
  struct tm tmv;
  if (getLocalTime(&tmv, 0)) {
    strftime(out, n, "%H:%M:%S %d/%m/%Y", &tmv);
  } else {
    unsigned s = static_cast<unsigned>(now_ms() / 1000);
    snprintf(out, n, "uptime %uh%02um%02us", s / 3600, (s / 60) % 60, s % 60);
  }
}

// Trả về true nếu đã qua cooldown cho key này (và ghi nhận thời điểm gửi).
bool cooldown_ok(const char *key) {
  int64_t t = now_ms();
  CooldownSlot *free_slot = nullptr;
  CooldownSlot *oldest = &g_slots[0];
  for (auto &s : g_slots) {
    if (s.key[0] && strcmp(s.key, key) == 0) {
      if (t - s.last_ms < TELEGRAM_COOLDOWN_MS) {
        return false;
      }
      s.last_ms = t;
      return true;
    }
    if (!s.key[0] && !free_slot) {
      free_slot = &s;
    }
    if (s.last_ms < oldest->last_ms) {
      oldest = &s;
    }
  }
  CooldownSlot *use = free_slot ? free_slot : oldest;
  snprintf(use->key, sizeof(use->key), "%s", key);
  use->last_ms = t;
  return true;
}

bool enqueue(const char *text) {
  if (!g_queue) {
    return false;
  }
  TgMsg m;
  snprintf(m.text, sizeof(m.text), "%s", text);
  return xQueueSend(g_queue, &m, 0) == pdTRUE;
}

size_t url_encode(const char *in, char *out, size_t out_size) {
  static const char *hex = "0123456789ABCDEF";
  size_t n = 0;
  for (const unsigned char *p = reinterpret_cast<const unsigned char *>(in); *p; ++p) {
    bool safe = (*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') ||
                *p == '-' || *p == '_' || *p == '.' || *p == '~';
    if (safe) {
      if (n + 1 >= out_size) break;
      out[n++] = static_cast<char>(*p);
    } else {
      if (n + 3 >= out_size) break;
      out[n++] = '%';
      out[n++] = hex[*p >> 4];
      out[n++] = hex[*p & 15];
    }
  }
  out[n] = '\0';
  return n;
}

// Trả về HTTP status (200 = OK) hoặc <=0 nếu lỗi kết nối.
int telegram_post(const char *text) {
  if (WiFi.status() != WL_CONNECTED) {
    return -1;
  }
  static char enc[kMsgMax * 3 + 8];
  url_encode(text, enc, sizeof(enc));

  char body[kMsgMax * 3 + 96];
  int blen = snprintf(body, sizeof(body), "chat_id=%s&text=%s", TELEGRAM_CHAT_ID, enc);

  WiFiClientSecure client;
  client.setInsecure();  // Chỉ gửi thông báo; không kiểm tra chứng chỉ để tiết kiệm RAM/flash.
  client.setTimeout(8);
  client.setHandshakeTimeout(10);
  if (!client.connect("api.telegram.org", 443)) {
    return -2;
  }
  client.printf(
    "POST /bot%s/sendMessage HTTP/1.1\r\nHost: api.telegram.org\r\n"
    "Content-Type: application/x-www-form-urlencoded\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
    TELEGRAM_BOT_TOKEN, blen);
  client.write(reinterpret_cast<const uint8_t *>(body), blen);

  int status = -3;
  uint32_t deadline = millis() + 8000;
  char line[64];
  size_t li = 0;
  while (millis() < deadline) {
    if (client.available()) {
      int c = client.read();
      if (c == '\n' || li >= sizeof(line) - 1) {
        line[li] = '\0';
        if (strncmp(line, "HTTP/", 5) == 0) {
          const char *sp = strchr(line, ' ');
          status = sp ? atoi(sp + 1) : -4;
        }
        break;
      }
      if (c != '\r') {
        line[li++] = static_cast<char>(c);
      }
    } else if (!client.connected()) {
      break;
    } else {
      vTaskDelay(pdMS_TO_TICKS(10));
    }
  }
  client.stop();
  return status;
}

void telegram_task(void *) {
  // Chờ NTP một chút để tin nhắn có giờ thật (không bắt buộc).
  vTaskDelay(pdMS_TO_TICKS(1500));
  TgMsg m;
  int64_t last_sent = 0;
  while (true) {
    if (xQueueReceive(g_queue, &m, portMAX_DELAY) != pdTRUE) {
      continue;
    }
    int64_t gap = now_ms() - last_sent;
    if (last_sent > 0 && gap < kMinGapMs) {
      vTaskDelay(pdMS_TO_TICKS(kMinGapMs - gap));
    }
    int64_t t0 = now_ms();
    int status = telegram_post(m.text);
    if (status != 200) {
      Serial.printf("[tg] send failed (%d), retry...\n", status);
      vTaskDelay(pdMS_TO_TICKS(1500));
      status = telegram_post(m.text);
    }
    last_sent = now_ms();
    Serial.printf("[tg] \"%s\" -> HTTP %d (%lld ms, free_int=%u)\n",
                  m.text, status, static_cast<long long>(last_sent - t0),
                  static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
  }
}

}  // namespace

bool telegram_notify_enabled() {
  return configured();
}

void telegram_notify_init() {
  if (g_started) {
    return;
  }
  if (!configured()) {
    Serial.println("[tg] disabled (điền TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID trong telegram_config.h)");
    return;
  }
  configTime(7 * 3600, 0, "pool.ntp.org", "time.google.com");
  g_queue = xQueueCreate(4, sizeof(TgMsg));
  if (!g_queue) {
    Serial.println("[tg] FAILED to create queue");
    return;
  }
  // Core 1, ưu tiên 3 (cao hơn AI = 2, thấp hơn httpd): chỉ chạy ngắn khi có tin; không tranh CPU với WiFi trên core 0.
  if (xTaskCreatePinnedToCore(telegram_task, "tg_task", 12288, nullptr, 3, nullptr, 1) != pdPASS) {
    Serial.println("[tg] FAILED to create task");
    return;
  }
  g_started = true;
  Serial.println("[tg] enabled");
#if TELEGRAM_SEND_BOOT_MESSAGE
  char msg[kMsgMax];
  snprintf(msg, sizeof(msg), "ESP32 camera online: http://%s", WiFi.localIP().toString().c_str());
  enqueue(msg);
#endif
}

void telegram_notify_face_event(const char *status, const char *name, float sim) {
  if (!g_started || !status) {
    return;
  }
  bool matched = strcmp(status, "matched") == 0 && name && name[0];
  bool unknown = strcmp(status, "unknown") == 0;
  int64_t t = now_ms();

  if (matched) {
    g_unknown_hits = 0;
    char key[32];
    snprintf(key, sizeof(key), "m:%s", name);
    if (!cooldown_ok(key)) {
      return;
    }
    char ts[40];
    format_time(ts, sizeof(ts));
    char msg[kMsgMax];
    snprintf(msg, sizeof(msg), "\xE2\x9C\x85 %s đã xác thực (độ giống %d%%) - %s",
             name, static_cast<int>(sim * 100.0f + 0.5f), ts);
    if (!enqueue(msg)) {
      Serial.println("[tg] queue full, drop");
    }
    return;
  }

#if TELEGRAM_NOTIFY_UNKNOWN
  if (unknown) {
    if (t - g_unknown_last_ms > 2000) {
      g_unknown_hits = 0;
    }
    g_unknown_last_ms = t;
    if (++g_unknown_hits < TELEGRAM_UNKNOWN_MIN_HITS) {
      return;
    }
    if (!cooldown_ok("unknown")) {
      return;
    }
    g_unknown_hits = 0;
    char ts[40];
    format_time(ts, sizeof(ts));
    char msg[kMsgMax];
    snprintf(msg, sizeof(msg), "\xE2\x9A\xA0\xEF\xB8\x8F Phát hiện người lạ - %s", ts);
    if (!enqueue(msg)) {
      Serial.println("[tg] queue full, drop");
    }
  }
#else
  (void)unknown;
  (void)t;
#endif
}

bool telegram_notify_send_test() {
  if (!g_started) {
    return false;
  }
  char ts[40];
  format_time(ts, sizeof(ts));
  char msg[kMsgMax];
  snprintf(msg, sizeof(msg), "Test Telegram từ ESP32 - %s", ts);
  return enqueue(msg);
}

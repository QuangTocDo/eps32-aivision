#pragma once

#include <stdbool.h>

// Khởi tạo task gửi Telegram (không chặn luồng nhận diện). Gọi sau khi WiFi đã kết nối.
void telegram_notify_init();

// true nếu đã cấu hình BOT TOKEN + CHAT ID trong telegram_config.h.
bool telegram_notify_enabled();

// Gọi cho mỗi kết quả nhận diện ("matched" / "unknown"). Tự lọc cooldown, không chặn.
void telegram_notify_face_event(const char *status, const char *name, float sim);

// Đưa 1 tin nhắn thử vào hàng đợi. Trả về false nếu Telegram chưa bật hoặc hàng đợi đầy.
bool telegram_notify_send_test();

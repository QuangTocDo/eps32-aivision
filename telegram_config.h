#pragma once

// ===========================
// Telegram notification config
// ===========================
// 1. Tạo bot qua @BotFather -> lấy BOT TOKEN (dạng 123456789:AAxxxxxxxx...).
// 2. Nhắn 1 tin cho bot, mở https://api.telegram.org/bot<TOKEN>/getUpdates -> lấy "chat":{"id":...}.
//    (Chat nhóm có id âm, ví dụ -1001234567890.)
// Để trống một trong hai thì tính năng Telegram tự tắt.
#define TELEGRAM_BOT_TOKEN "9150080228:AAEGjlKl8A1TT-PMAiBgC00cRMChWpwF57o"
#define TELEGRAM_CHAT_ID "-5264618094"

// Khoảng nghỉ tối thiểu giữa 2 thông báo cho cùng một người (hoặc cùng "người lạ").
#define TELEGRAM_COOLDOWN_MS 10000

// 1 = báo cả người lạ, 0 = chỉ báo người đã đăng ký.
#define TELEGRAM_NOTIFY_UNKNOWN 1

// Người lạ chỉ được báo khi thấy liên tiếp từng này lần nhận diện (giảm báo nhầm khi nhận diện chập chờn).
#define TELEGRAM_UNKNOWN_MIN_HITS 3

// Gửi 1 tin "ESP32 online + IP" mỗi lần khởi động.
#define TELEGRAM_SEND_BOOT_MESSAGE 1

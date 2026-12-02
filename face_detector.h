#pragma once

#include <stddef.h>
#include <stdint.h>
#include "dl_image_define.hpp"

/**
 * @brief Initialize the on-device ESPDet 416x416 + MNP + MFN_S8_V1 pipeline (models in Flash rodata).
 * @return true on success, false if PSRAM/model initialization failed.
 */
bool face_detector_init();

/**
 * @brief Update detection confidence threshold (0.10f - 0.90f, default 0.50f).
 * @param score_thr Confidence score threshold for ESPDet postprocessing.
 */
void face_detector_set_threshold(float score_thr);

/**
 * @brief Get current detection confidence threshold as integer percentage [10..90].
 */
int face_detector_get_threshold_pct();

/**
 * @brief Enable or disable on-device face recognition (MFN_S8_V1).
 */
void face_detector_set_rec_enabled(bool enabled);

/**
 * @brief Check if on-device face recognition is currently enabled.
 */
bool face_detector_get_rec_enabled();

/**
 * @brief Update face recognition cosine similarity threshold (0.35f - 0.85f, default 0.55f).
 */
void face_detector_set_rec_threshold(float thr);

/**
 * @brief Get face recognition similarity threshold as integer percentage [35..85].
 */
int face_detector_get_rec_threshold_pct();

/**
 * @brief Return true when an enrollment request is waiting for the next frame.
 */
bool face_detector_has_pending_enroll();

/**
 * @brief Request Core-0 face_detect_task to enroll the largest face in the next processed frame.
 */
int face_detector_request_enroll(const char *name, char *json_buf, size_t buf_size, uint32_t timeout_ms = 3500);

/**
 * @brief Serialize enrolled person list as JSON into buf.
 */
int face_detector_get_enrolled_json(char *buf, size_t buf_size);

/**
 * @brief Delete all samples belonging to name from SPIFFS DB.
 */
int face_detector_delete_person(const char *name);

/**
 * @brief Clear all enrolled face samples from SPIFFS DB.
 */
bool face_detector_clear_enrolled();

/**
 * @brief Return minimal task yield delay (ms) for Core-0 face_detect_task in every-frame mode.
 */
int face_detector_get_recommended_delay_ms();

/**
 * @brief Run ESPDet + MNP + optional MFN_S8_V1 recognition on an RGB565BE camera buffer.
 * @param rgb565_buf Raw camera PIXFORMAT_RGB565 (big-endian) pixel buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param draw_annotations When true, draws green bounding boxes and red 5-point landmarks in-place.
 * @return Number of detected faces.
 */
int face_detector_detect_rgb565(uint8_t *rgb565_buf, uint16_t width, uint16_t height, bool draw_annotations = false);

/**
 * @brief Draw the latest cached detection boxes and 5-point landmarks onto an RGB565BE buffer (non-blocking, <0.1ms).
 */
void face_detector_draw_cached_rgb565(uint8_t *rgb565_buf, uint16_t width, uint16_t height);

/**
 * @brief Run ESPDet + MNP + optional MFN_S8_V1 recognition on an RGB888 or RGB565BE image.
 * @param img Image buffer to inspect and optionally annotate in-place.
 * @param draw_annotations When true, draws green bounding boxes and red 5-point landmarks.
 * @return Number of detected faces.
 */
int face_detector_detect(dl::image::img_t &img, bool draw_annotations = true);

/**
 * @brief Decode a JPEG buffer, run face detection/recognition, and optionally re-encode with annotations.
 * @param jpg_buf Input JPEG bytes.
 * @param jpg_len Input JPEG length.
 * @param draw_annotations When true and faces > 0, outputs an annotated JPEG in *out_jpg (caller must free()).
 * @param out_jpg Optional output JPEG buffer pointer.
 * @param out_len Optional output JPEG length pointer.
 * @return Number of detected faces.
 */
int face_detector_detect_jpeg(const uint8_t *jpg_buf,
                              size_t jpg_len,
                              bool draw_annotations,
                              uint8_t **out_jpg = nullptr,
                              size_t *out_len = nullptr);

/**
 * @brief Serialize the latest face detection + recognition result as JSON into buf.
 * @param buf Destination buffer.
 * @param buf_size Size of buf in bytes.
 * @param enabled Current face_detect enable state.
 * @return Number of bytes written (excluding NUL).
 */
int face_detector_get_json(char *buf, size_t buf_size, bool enabled);

/**
 * @brief Serialize the recent recognition event log ring buffer as JSON into buf.
 */
int face_detector_get_events_json(char *buf, size_t buf_size);

/**
 * @brief Clear the in-memory recognition event log ring buffer.
 */
void face_detector_clear_events();

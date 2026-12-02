#pragma once

#include <stddef.h>
#include <stdint.h>
#include <vector>

#include "dl_image_define.hpp"

struct FaceRecMatch {
  bool matched = false;
  float similarity = 0.0f;
  char name[32] = {0};
};

/**
 * @brief Initialize the on-device MFN_S8_V1 face embedding model and load SPIFFS DB.
 * @return true on success, false if model initialization failed.
 */
bool face_recognizer_init();

/**
 * @brief Update cosine similarity threshold (0.35f - 0.85f, default 0.55f).
 */
void face_recognizer_set_threshold(float thr);

/**
 * @brief Get current cosine similarity threshold as integer percentage [35..85].
 */
int face_recognizer_get_threshold_pct();

/**
 * @brief Get total number of stored face samples across all enrolled people.
 */
int face_recognizer_get_sample_count();

/**
 * @brief Extract L2-normalized embedding from RGB888 image using 5-point landmarks (size 10).
 */
bool face_recognizer_extract(const dl::image::img_t &img,
                             const std::vector<int> &landmarks,
                             std::vector<float> &out_feat);

/**
 * @brief Identify a face against the enrolled database using cosine similarity.
 */
FaceRecMatch face_recognizer_identify(const dl::image::img_t &img, const std::vector<int> &landmarks);

/**
 * @brief Enroll one face sample for raw_name and persist to SPIFFS.
 * @return >= 1 total samples for that person on success; <= 0 on failure (reason in err_buf).
 */
int face_recognizer_enroll(const dl::image::img_t &img,
                           const std::vector<int> &landmarks,
                           const char *raw_name,
                           char *err_buf,
                           size_t err_buf_size,
                           int *out_person_samples = nullptr);

/**
 * @brief Delete all stored samples belonging to raw_name and persist to SPIFFS.
 * @return Number of deleted samples.
 */
int face_recognizer_delete_person(const char *raw_name);

/**
 * @brief Remove all enrolled samples from memory and SPIFFS.
 */
bool face_recognizer_clear_all();

/**
 * @brief Serialize enrolled persons summary as JSON into buf.
 */
int face_recognizer_get_list_json(char *buf, size_t buf_size);

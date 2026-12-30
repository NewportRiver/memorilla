#ifndef BLOOD_TOKENIZER_H
#define BLOOD_TOKENIZER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct blood_tokenizer blood_tokenizer;
blood_tokenizer *blood_tokenizer_open(const char *vocab_path, uint32_t max_length, char *err, uint32_t err_len);
void blood_tokenizer_close(blood_tokenizer *t);
int blood_tokenizer_encode_one(blood_tokenizer *t, const uint8_t *text, uint32_t text_len, int64_t *ids, int64_t *mask, int64_t *types, uint32_t capacity, uint32_t *count, uint32_t *truncated, char *err, uint32_t err_len);
int blood_tokenizer_encode_batch(blood_tokenizer *t, const uint8_t *const *texts, const uint32_t *lengths, uint32_t batch, int64_t *ids, int64_t *mask, int64_t *types, uint32_t width, uint32_t *truncated, char *err, uint32_t err_len);
#ifdef __cplusplus
}
#endif
#endif

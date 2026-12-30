#ifndef BLOOD_ORT_SHIM_H
#define BLOOD_ORT_SHIM_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct blood_ort_session blood_ort_session;
blood_ort_session *blood_ort_open(const char *model_path, int32_t threads, char *error, uint64_t error_len);
int32_t blood_ort_run(blood_ort_session *session, const int64_t *input_ids, const int64_t *attention_mask, const int64_t *token_type_ids, int64_t batch, int64_t sequence, float *output, uint64_t output_len, int64_t *out_batch, int64_t *out_sequence, int64_t *out_hidden, char *error, uint64_t error_len);
void blood_ort_close(blood_ort_session *session);
#ifdef __cplusplus
}
#endif
#endif

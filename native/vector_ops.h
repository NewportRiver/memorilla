#ifndef MEMORILLA_VECTOR_OPS_H
#define MEMORILLA_VECTOR_OPS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int memorilla_dot_f32(const float *a,const float *b,uint32_t n,float *out);
int memorilla_cosine_f32(const float *a,const float *b,uint32_t n,float *out);
#ifdef __cplusplus
}
#endif
#endif

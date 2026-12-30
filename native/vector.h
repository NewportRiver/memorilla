#ifndef MEMORILLA_VECTOR_H
#define MEMORILLA_VECTOR_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int memorilla_cosine(const float *a,const float *b,uint32_t dim,float *out);
int memorilla_cosine_top1(const float *query,const float *vectors,uint32_t count,uint32_t dim,uint32_t *index,float *score);
#ifdef __cplusplus
}
#endif
#endif

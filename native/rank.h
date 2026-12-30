#ifndef MEMORILLA_RANK_H
#define MEMORILLA_RANK_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int memorilla_hybrid_score(float lexical,float cosine,float lexical_weight,float *out);
int memorilla_hybrid_top1(const float *lexical,const float *cosine,uint32_t n,float lexical_weight,uint32_t *index,float *score);
#ifdef __cplusplus
}
#endif
#endif

#include "rank.h"
#include <math.h>
int memorilla_hybrid_score(float l,float c,float w,float*out){if(!out||!isfinite(l)||!isfinite(c)||!isfinite(w)||w<0||w>1)return 0;*out=w*l+(1.0f-w)*c;return isfinite(*out);}
int memorilla_hybrid_top1(const float*l,const float*c,uint32_t n,float w,uint32_t*i,float*s){if(!l||!c||!i||!s||!n)return 0;float best=-INFINITY;uint32_t bi=0;for(uint32_t k=0;k<n;k++){float x;if(!memorilla_hybrid_score(l[k],c[k],w,&x))return 0;if(x>best){best=x;bi=k;}}*i=bi;*s=best;return 1;}

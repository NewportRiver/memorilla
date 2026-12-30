#include "vector.h"
#include <math.h>
int memorilla_cosine(const float*a,const float*b,uint32_t d,float*o){if(!a||!b||!o||!d)return 0;double dot=0,aa=0,bb=0;for(uint32_t i=0;i<d;i++){if(!isfinite(a[i])||!isfinite(b[i]))return 0;dot+=(double)a[i]*b[i];aa+=(double)a[i]*a[i];bb+=(double)b[i]*b[i];}if(aa==0||bb==0)return 0;*o=(float)(dot/sqrt(aa*bb));return isfinite(*o);}
int memorilla_cosine_top1(const float*q,const float*v,uint32_t n,uint32_t d,uint32_t*i,float*s){if(!q||!v||!i||!s||!n||!d)return 0;float best=-INFINITY;uint32_t bi=0;for(uint32_t k=0;k<n;k++){float x;if(!memorilla_cosine(q,v+(size_t)k*d,d,&x))return 0;if(x>best){best=x;bi=k;}}*i=bi;*s=best;return 1;}

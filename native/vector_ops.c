#include "vector_ops.h"
#include <math.h>
int memorilla_dot_f32(const float*a,const float*b,uint32_t n,float*out){if(!a||!b||!out||!n)return 0;double s=0;for(uint32_t i=0;i<n;i++){if(!isfinite(a[i])||!isfinite(b[i]))return 0;s+=(double)a[i]*b[i];}*out=(float)s;return isfinite(*out);}
int memorilla_cosine_f32(const float*a,const float*b,uint32_t n,float*out){if(!a||!b||!out||!n)return 0;double d=0,aa=0,bb=0;for(uint32_t i=0;i<n;i++){if(!isfinite(a[i])||!isfinite(b[i]))return 0;d+=(double)a[i]*b[i];aa+=(double)a[i]*a[i];bb+=(double)b[i]*b[i];}if(!(aa>0&&bb>0))return 0;*out=(float)(d/sqrt(aa*bb));return isfinite(*out);}

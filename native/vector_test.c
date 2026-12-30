#include "vector.h"
#include <stdio.h>
#include <math.h>
int main(void){float q[]={1,0},v[]={1,0,.7f,.7f,0,1},s;uint32_t i;if(!memorilla_cosine(q,v,2,&s)||fabsf(s-1)>1e-6f)return 1;if(!memorilla_cosine_top1(q,v,3,2,&i,&s)||i!=0||fabsf(s-1)>1e-6f)return 2;float z[]={0,0};if(memorilla_cosine(q,z,2,&s))return 3;printf("top1=%u cosine=%.3f zero_norm=rejected\n",i,s);return 0;}

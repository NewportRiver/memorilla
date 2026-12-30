#include "vector_ops.h"
#include <math.h>
#include <stdio.h>
int main(void){const float a[]={1,0,0},b[]={1,1,0},z[]={0,0,0},bad[]={NAN,1,0};float x=0;if(!memorilla_dot_f32(a,b,3,&x)||fabsf(x-1)>1e-6f)return 1;if(!memorilla_cosine_f32(a,b,3,&x)||fabsf(x-0.70710678f)>1e-6f)return 2;if(memorilla_cosine_f32(a,z,3,&x))return 3;if(memorilla_dot_f32(a,bad,3,&x))return 4;printf("dot=%.8f cosine=%.8f invalid=ok\n",1.0f,0.70710678f);return 0;}

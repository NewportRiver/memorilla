#include "blood_tokenizer.h"
#include <stdio.h>
int main(int /*c*/,char**v){char e[128]={0};blood_tokenizer*t=blood_tokenizer_open(v[1],16,e,128);if(!t){puts(e);return 1;}const unsigned char x[]={0x66,0xC3,0x28,0x67,0};int64_t a[16],m[16],ty[16];unsigned n,tr;if(!blood_tokenizer_encode(t,x,4,a,m,ty,16,&n,&tr,e,128)){puts(e);return 1;}printf("n=%u ids=",n);for(unsigned i=0;i<n;i++)printf("%lld,",(long long)a[i]);puts("");blood_tokenizer_close(t);return 0;}

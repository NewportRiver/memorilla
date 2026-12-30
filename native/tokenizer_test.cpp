#include "blood_tokenizer.h"
#include <stdio.h>
#include <string.h>
int main(int /*c*/,char**v){char e[128]={0};blood_tokenizer*t=blood_tokenizer_open(v[1],16,e,128);if(!t){puts(e);return 1;}int64_t a[16],m[16],ty[16];unsigned n,tr;if(!blood_tokenizer_encode(t,(unsigned char*)v[2],strlen(v[2]),a,m,ty,16,&n,&tr,e,128)){puts(e);return 1;}printf("n=%u trunc=%u ids=",n,tr);for(unsigned i=0;i<n;i++)printf("%lld,",(long long)a[i]);puts("");blood_tokenizer_close(t);}

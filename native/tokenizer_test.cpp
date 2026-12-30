#include "blood_tokenizer.h"
#include <stdio.h>
#include <string.h>
int main(int /*c*/,char**v){char e[128]={0};blood_tokenizer*t=blood_tokenizer_open(v[1],16,e,128);if(!t){puts(e);return 1;}const uint8_t*a=(const uint8_t*)v[2],*b=(const uint8_t*)v[3];const uint8_t*xs[]={a,b};uint32_t ns[]={unsigned(strlen(v[2])),unsigned(strlen(v[3]))};int64_t ids[16],m[16],ty[16];uint32_t tr[2];if(!blood_tokenizer_encode_batch(t,xs,ns,2,ids,m,ty,8,tr,e,128)){puts(e);return 1;}for(int r=0;r<2;r++){printf("row%d trunc=%u ids=",r,tr[r]);for(int i=0;i<8;i++)printf("%lld/%lld,",(long long)ids[r*8+i],(long long)m[r*8+i]);puts("");}blood_tokenizer_close(t);}

#include "checkpoint.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(void){char e[128]={0};const uint8_t x[]={1,2,3,4};uint8_t y[8]={};uint32_t n=0;if(!memorilla_checkpoint_save("native/.cp",x,4,e,sizeof(e))||!memorilla_checkpoint_load("native/.cp",y,8,&n,e,sizeof(e))||n!=4||memcmp(x,y,4))return 1;FILE*f=fopen("native/.bad","wb");fwrite("MMCP",1,4,f);fclose(f);if(memorilla_checkpoint_load("native/.bad",y,8,&n,e,sizeof(e)))return 2;printf("roundtrip_bytes=%u truncated_rejected=1\n",n);unlink("native/.cp");unlink("native/.bad");return 0;}

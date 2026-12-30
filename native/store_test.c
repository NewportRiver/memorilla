#include "store.h"
#include <stdio.h>
#include <string.h>
int main(void){char e[128]={0},out[64];uint32_t n=0;memorilla_store*s=memorilla_store_open("native/.store-test.db",e,sizeof(e));if(!s)return 1;if(!memorilla_store_put(s,"a","hello",e,sizeof(e)))return 2;if(!memorilla_store_get(s,"a",out,sizeof(out),&n,e,sizeof(e)))return 3;memorilla_store_close(s);s=memorilla_store_open("native/.store-test.db",e,sizeof(e));if(!s||!memorilla_store_get(s,"a",out,sizeof(out),&n,e,sizeof(e))||strcmp(out,"hello")||n!=5)return 4;printf("persisted=%s bytes=%u\n",out,n);memorilla_store_close(s);return 0;}

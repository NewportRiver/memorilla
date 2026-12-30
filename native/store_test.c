#include "store.h"
#include <stdio.h>
#include <string.h>
int main(void){char e[128]={0},out[64],id[32];uint32_t n=0;memorilla_store*s=memorilla_store_open("native/.store-test.db",e,sizeof(e));if(!s)return 1;if(!memorilla_store_put(s,"a","hello vector retrieval",e,sizeof(e))||!memorilla_store_put(s,"b","unrelated text",e,sizeof(e)))return 2;if(!memorilla_store_search_first(s,"vector",id,sizeof(id),e,sizeof(e))||strcmp(id,"a"))return 3;if(!memorilla_store_get(s,"a",out,sizeof(out),&n,e,sizeof(e))||strcmp(out,"hello vector retrieval"))return 4;printf("search=%s text=%s\n",id,out);memorilla_store_close(s);return 0;}

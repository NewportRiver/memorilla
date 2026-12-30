#include "blood_ort_shim.h"
#include <stdio.h>
#include <stdint.h>
int main(int argc,char**argv){if(argc!=2)return 2;char e[256]={0};blood_ort_session*s=blood_ort_open(argv[1],1,e,sizeof(e));if(!s){fprintf(stderr,"open:%s\n",e);return 1;}int64_t ids[8]={101,7592,2088,999,102,0,0,0},mask[8]={1,1,1,1,1,0,0,0},types[8]={0};float out[8*384];int64_t b=0,n=0,h=0;if(!blood_ort_run(s,ids,mask,types,1,8,out,sizeof(out),&b,&n,&h,e,sizeof(e))){fprintf(stderr,"run:%s\n",e);blood_ort_close(s);return 1;}printf("shape=%lldx%lldx%lld first=%+.9f\n",(long long)b,(long long)n,(long long)h,out[0]);blood_ort_close(s);return 0;}

#include "blood_ort_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec/1e9;}
static long proc_value(const char *key){FILE*f=fopen("/proc/self/status","r");if(!f)return -1;char line[128];long v=-1;while(fgets(line,sizeof(line),f)){if(strncmp(line,key,strlen(key))==0){sscanf(line+strlen(key),"%ld",&v);break;}}fclose(f);return v;}
int main(int argc,char**argv){if(argc!=2)return 2;char e[256]={0};int64_t ids[8]={101,7592,2088,999,102,0,0,0},mask[8]={1,1,1,1,1,0,0,0},types[8]={0};float out[8*384];int64_t b,n,h;double t0=now();blood_ort_session*s=blood_ort_open(argv[1],1,e,sizeof(e));double opened=now();if(!s){fprintf(stderr,"open:%s\n",e);return 1;}double first=now();if(!blood_ort_run(s,ids,mask,types,1,8,out,sizeof(out),&b,&n,&h,e,sizeof(e))){fprintf(stderr,"run:%s\n",e);blood_ort_close(s);return 1;}double first_done=now();double warm_start=now();for(int i=0;i<20;i++)if(!blood_ort_run(s,ids,mask,types,1,8,out,sizeof(out),&b,&n,&h,e,sizeof(e))){fprintf(stderr,"warm:%s\n",e);blood_ort_close(s);return 1;}double warm_done=now();printf("cold_open_ms=%.3f first_inference_ms=%.3f warm_mean_ms=%.3f warm_runs=20 output=%lldx%lldx%lld first=%+.9f rss_kb=%ld threads=%ld total_ms=%.3f\n",(opened-t0)*1000,(first_done-first)*1000,(warm_done-warm_start)*1000/20, (long long)b,(long long)n,(long long)h,out[0],proc_value("VmRSS:"),proc_value("Threads:"),(warm_done-t0)*1000);blood_ort_close(s);return 0;}

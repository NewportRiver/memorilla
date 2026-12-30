#include "blood_tokenizer.h"
#include "blood_ort_shim.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
int main(int c,char**v){if(c!=4){fprintf(stderr,"usage: %s vocab model text\n",v[0]);return 2;}char e[256]={};blood_tokenizer*t=blood_tokenizer_open(v[1],128,e,sizeof(e));if(!t){fprintf(stderr,"tokenizer:%s\n",e);return 1;}int64_t ids[128],mask[128],types[128],n=0;uint32_t count=0,tr=0;if(!blood_tokenizer_encode_one(t,(const uint8_t*)v[3],(uint32_t)strlen(v[3]),ids,mask,types,128,&count,&tr,e,sizeof(e))){fprintf(stderr,"encode:%s\n",e);return 1;}n=count;blood_ort_session*s=blood_ort_open(v[2],1,e,sizeof(e));if(!s){fprintf(stderr,"open:%s\n",e);return 1;}std::vector<float> out((size_t)n*384);int64_t b,seq,h;if(!blood_ort_run(s,ids,mask,types,1,n,out.data(),out.size()*sizeof(float),&b,&seq,&h,e,sizeof(e))){fprintf(stderr,"run:%s\n",e);return 1;}float z[384]={};int used=0;for(int64_t i=0;i<n;i++)if(mask[i]){for(int j=0;j<384;j++)z[j]+=out[(size_t)i*384+j];used++;}double norm=0;for(float&x:z){x/=used;norm+=(double)x*x;}norm=sqrt(norm);for(float&x:z)x=(float)(x/norm);printf("tokens=%u truncated=%u shape=%lldx%lldx%lld norm=%.9f first=%+.9f second=%+.9f\n",count,tr,(long long)b,(long long)seq,(long long)h,norm,z[0],z[1]);blood_ort_close(s);blood_tokenizer_close(t);return 0;}

#include "checkpoint.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
static void ce(char*e,uint32_t n,const char*s){if(n)snprintf(e,n,"%s: %s",s,strerror(errno));}
int memorilla_checkpoint_save(const char*p,const uint8_t*d,uint32_t l,char*e,uint32_t n){if(!p||(!d&&l)){if(n)snprintf(e,n,"invalid checkpoint arguments");return 0;}char tmp[1024];int z=snprintf(tmp,sizeof(tmp),"%s.tmp",p);if(z<0||(size_t)z>=sizeof(tmp)){if(n)snprintf(e,n,"checkpoint path too long");return 0;}int f=open(tmp,O_WRONLY|O_CREAT|O_TRUNC,0600);if(f<0){ce(e,n,"open");return 0;}uint8_t h[12]={'M','M','C','P',1,0,0,0,(uint8_t)l,(uint8_t)(l>>8),(uint8_t)(l>>16),(uint8_t)(l>>24)};ssize_t w=write(f,h,12);if(w!=12||(l&&write(f,d,l)!=(ssize_t)l)||fsync(f)!=0){ce(e,n,"write");close(f);unlink(tmp);return 0;}if(close(f)!=0||rename(tmp,p)!=0){ce(e,n,"rename");unlink(tmp);return 0;}return 1;}
int memorilla_checkpoint_load(const char*p,uint8_t*d,uint32_t cap,uint32_t*l,char*e,uint32_t n){if(!p||!d||!l){if(n)snprintf(e,n,"invalid checkpoint arguments");return 0;}int f=open(p,O_RDONLY);if(f<0){ce(e,n,"open");return 0;}uint8_t h[12];if(read(f,h,12)!=12||memcmp(h,"MMCP",4)||h[4]!=1){if(n)snprintf(e,n,"invalid checkpoint header");close(f);return 0;}uint32_t x=(uint32_t)h[8]|((uint32_t)h[9]<<8)|((uint32_t)h[10]<<16)|((uint32_t)h[11]<<24);if(x>cap||read(f,d,x)!=(ssize_t)x){if(n)snprintf(e,n,"invalid checkpoint payload");close(f);return 0;}*l=x;close(f);return 1;}

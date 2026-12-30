#include "rank.h"
#include <stdio.h>
#include <math.h>
int main(void){float l[]={1,.2f,.8f},c[]={.1f,.99f,.4f},s;uint32_t i;if(!memorilla_hybrid_score(1,.1f,.5f,&s)||fabsf(s-.55f)>1e-6f)return 1;if(!memorilla_hybrid_top1(l,c,3,.5f,&i,&s)||i!=2)return 2;if(memorilla_hybrid_score(1,.1f,2,&s))return 3;printf("top1=%u score=%.3f invalid_weight=rejected\n",i,s);return 0;}

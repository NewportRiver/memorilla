#include "blood_tokenizer.h"
#include <unicode/unistr.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstring>
struct blood_tokenizer { std::unordered_map<std::string,int64_t> v; uint32_t max; int64_t unk,cls,sep; };
static void seterr(char*e,uint32_t n,const char*s){if(n){std::strncpy(e,s,n-1);e[n-1]=0;}}
static bool punct(UChar32 c){return u_ispunct(c)||(!u_isalnum(c)&&!u_isWhitespace(c));}
static std::vector<std::string> words(const uint8_t*p,uint32_t n){UErrorCode st=U_ZERO_ERROR; icu::UnicodeString x=icu::UnicodeString::fromUTF8(icu::StringPiece((const char*)p,n)); const icu::Normalizer2*nf=icu::Normalizer2::getNFDInstance(st); x=nf->normalize(x,st); std::vector<std::string>o; std::string cur; for(int32_t i=0;i<x.length();){UChar32 c=x.char32At(i);i+=U16_LENGTH(c); if(c==0xfffd)continue; if(u_getIntPropertyValue(c,UCHAR_GENERAL_CATEGORY)==U_NON_SPACING_MARK)continue; if(u_isspace(c)||punct(c)){if(!cur.empty()){o.push_back(cur);cur.clear();}if(punct(c)){icu::UnicodeString q(c);std::string z;q.toUTF8String(z);o.push_back(z);}}else{if(c<128){cur.push_back((char)u_tolower(c));}else{icu::UnicodeString q(c);std::string z;q.toUTF8String(z);cur+=z;}}}if(!cur.empty())o.push_back(cur);return o;}
static void wp(const blood_tokenizer*t,const std::string&w,std::vector<int64_t>&out){auto it=t->v.find(w);if(it!=t->v.end()){out.push_back(it->second);return;}if(w.size()>100){out.push_back(t->unk);return;}size_t s=0;while(s<w.size()){size_t e=w.size();int64_t id=-1;while(e>s){std::string q=(s?"##":"")+w.substr(s,e-s);auto z=t->v.find(q);if(z!=t->v.end()){id=z->second;break;}--e;}if(id<0){out.push_back(t->unk);return;}out.push_back(id);s=e;}}
blood_tokenizer*blood_tokenizer_open(const char*p,uint32_t m,char*e,uint32_t n){std::ifstream f(p);if(!f){seterr(e,n,"vocab open failed");return nullptr;}auto*t=new blood_tokenizer;t->max=m;std::string s;int64_t i=0;while(std::getline(f,s)){if(!s.empty()&&s.back()=='\r')s.pop_back();t->v.emplace(s,i++);}t->unk=t->v["[UNK]"];t->cls=t->v["[CLS]"];t->sep=t->v["[SEP]"];if(!t->v.count("[UNK]")||!t->v.count("[CLS]")||!t->v.count("[SEP]")){delete t;seterr(e,n,"required special token missing");return nullptr;}return t;}
void blood_tokenizer_close(blood_tokenizer*t){delete t;}
int blood_tokenizer_encode_one(blood_tokenizer*t,const uint8_t*p,uint32_t n,int64_t*ids,int64_t*mask,int64_t*types,uint32_t cap,uint32_t*count,uint32_t*tr,char*e,uint32_t en){if(!t||!ids||!mask||!types||!count||!tr||cap<t->max){seterr(e,en,"invalid tokenizer arguments");return 0;}std::vector<int64_t>a{t->cls};for(auto&w:words(p,n))wp(t,w,a);a.push_back(t->sep);*tr=a.size()>t->max;if(*tr){a.resize(t->max-1);a.push_back(t->sep);}*count=a.size();for(uint32_t i=0;i<*count;i++){ids[i]=a[i];mask[i]=1;types[i]=0;}return 1;}
int blood_tokenizer_encode_batch(blood_tokenizer*t,const uint8_t*const*texts,const uint32_t*lengths,uint32_t batch,int64_t*ids,int64_t*mask,int64_t*types,uint32_t width,uint32_t*tr,char*e,uint32_t en){if(!t||!texts||!lengths||!ids||!mask||!types||!tr||width==0||width>t->max){seterr(e,en,"invalid batch arguments");return 0;}for(uint32_t b=0;b<batch;b++){std::vector<int64_t>a{t->cls};for(auto&w:words(texts[b],lengths[b]))wp(t,w,a);a.push_back(t->sep);tr[b]=a.size()>t->max;if(a.size()>width){a.resize(width-1);a.push_back(t->sep);}uint32_t n=std::min<uint32_t>(a.size(),width);for(uint32_t i=0;i<width;i++){ids[b*width+i]=i<n?a[i]:t->v["[PAD]"];mask[b*width+i]=i<n?1:0;types[b*width+i]=0;}}return 1;}

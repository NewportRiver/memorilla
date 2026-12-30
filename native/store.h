#ifndef MEMORILLA_STORE_H
#define MEMORILLA_STORE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct memorilla_store memorilla_store;
memorilla_store *memorilla_store_open(const char *path,char *err,uint32_t err_len);
void memorilla_store_close(memorilla_store *s);
int memorilla_store_put(memorilla_store *s,const char *id,const char *text,char *err,uint32_t err_len);
int memorilla_store_get(memorilla_store *s,const char *id,char *text,uint32_t cap,uint32_t *len,char *err,uint32_t err_len);
int memorilla_store_search_first(memorilla_store *s,const char *query,char *id,uint32_t cap,char *err,uint32_t err_len);
#ifdef __cplusplus
}
#endif
#endif

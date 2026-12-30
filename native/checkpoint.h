#ifndef MEMORILLA_CHECKPOINT_H
#define MEMORILLA_CHECKPOINT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int memorilla_checkpoint_save(const char *path,const uint8_t *data,uint32_t len,char *err,uint32_t err_len);
int memorilla_checkpoint_load(const char *path,uint8_t *data,uint32_t cap,uint32_t *len,char *err,uint32_t err_len);
#ifdef __cplusplus
}
#endif
#endif

#pragma once
#include <stdio.h>
#define ANDROID_LOG_DEBUG 3
#define ANDROID_LOG_ERROR 6
static inline int __android_log_write(int p, const char *t, const char *m){ fprintf(stderr,"[%s] %s\n",t,m); return 0; }
static inline int __android_log_print(int p, const char *t, const char *f, ...){ return 0; }

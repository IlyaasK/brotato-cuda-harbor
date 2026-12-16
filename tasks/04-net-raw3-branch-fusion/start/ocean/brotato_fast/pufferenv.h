/* Minimal standalone PufferLib environment compatibility layer for brotato_fast. */
#pragma once
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define PUF_GPU 1
#ifndef PUF_BACKEND
#define PUF_BACKEND PUF_GPU
#endif

typedef struct DictItem {
    char key[64];
    double value;
    char* str;
} DictItem;

typedef struct Dict {
    DictItem items[64];
    int count;
} Dict;

static inline DictItem* dict_find(Dict* d, const char* key) {
    if (!d || !key) return NULL;
    for (int i = 0; i < d->count; i++) {
        if (strcmp(d->items[i].key, key) == 0) return &d->items[i];
    }
    return NULL;
}

static inline void dict_set(Dict* d, const char* key, double value) {
    if (!d || !key) return;
    DictItem* it = dict_find(d, key);
    if (!it) {
        if (d->count >= 64) return;
        it = &d->items[d->count++];
        memset(it, 0, sizeof(*it));
        snprintf(it->key, sizeof(it->key), "%s", key);
    }
    it->value = value;
}

static inline void dict_set_str(Dict* d, const char* key, const char* value) {
    if (!d || !key) return;
    DictItem* it = dict_find(d, key);
    if (!it) {
        if (d->count >= 64) return;
        it = &d->items[d->count++];
        memset(it, 0, sizeof(*it));
        snprintf(it->key, sizeof(it->key), "%s", key);
    }
    it->str = (char*)value;
}

struct Log; /* defined by immutable brotato_fast_state.h */

typedef struct Agent {
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;
    struct Log* log;
    unsigned char* action_mask;
    int tag;
} Agent;

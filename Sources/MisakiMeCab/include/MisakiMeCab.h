#ifndef GLADE_MISAKI_MECAB_H
#define GLADE_MISAKI_MECAB_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct glade_mecab glade_mecab;
typedef void (*glade_mecab_token_callback)(const char *surface, size_t length,
    const char *features, unsigned int character_type, int unknown, void *context);
glade_mecab *glade_mecab_create(const char *dictionary, char *error, size_t capacity);
int glade_mecab_tokens(glade_mecab *tagger, const char *text, glade_mecab_token_callback callback,
    void *context, char *error, size_t capacity);
void glade_mecab_destroy(glade_mecab *tagger);
#ifdef __cplusplus
}
#endif
#endif

#ifndef GLADE_TEXT_FST_H
#define GLADE_TEXT_FST_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct GladeTextFST GladeTextFST;
GladeTextFST *glade_text_fst_create(const char *path, char *error, size_t error_capacity);
void glade_text_fst_destroy(GladeTextFST *engine);
// Apply the released byte-labelled transducer and return its least-cost output.
// The caller owns the returned string and releases it with glade_text_fst_free.
// Calls on the same engine must be serialized.
char *glade_text_fst_apply(GladeTextFST *engine, const char *text,
                          char *error, size_t error_capacity);
void glade_text_fst_free(char *text);

#ifdef __cplusplus
}
#endif
#endif

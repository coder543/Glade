#include "MisakiMeCab.h"
#include "vendor/mecab.h"
#include <cstdio>
#include <memory>
#include <string>

struct glade_mecab { std::unique_ptr<MeCab::Tagger> tagger; };
static void message(char *destination, size_t capacity, const char *text) {
    if (destination && capacity) std::snprintf(destination, capacity, "%s", text ? text : "MeCab failed");
}
glade_mecab *glade_mecab_create(const char *dictionary, char *error, size_t capacity) {
    const std::string rc = std::string(dictionary) + "/mecabrc";
    const char *arguments[] = {"glade-misaki", "-r", rc.c_str(), "-d", dictionary, "-C"};
    auto tagger = std::unique_ptr<MeCab::Tagger>(MeCab::createTagger(6, const_cast<char **>(arguments)));
    if (!tagger) { message(error, capacity, MeCab::getTaggerError()); return nullptr; }
    return new glade_mecab{std::move(tagger)};
}
int glade_mecab_tokens(glade_mecab *tagger, const char *text, glade_mecab_token_callback callback,
                      void *context, char *error, size_t capacity) {
    const auto *node = tagger->tagger->parseToNode(text);
    if (!node) { message(error, capacity, tagger->tagger->what()); return 0; }
    for (; node; node = node->next) {
        if (node->stat == MECAB_BOS_NODE || node->stat == MECAB_EOS_NODE) continue;
        callback(node->surface, node->length, node->feature, node->char_type,
                 node->stat == MECAB_UNK_NODE, context);
    }
    return 1;
}
void glade_mecab_destroy(glade_mecab *tagger) { delete tagger; }

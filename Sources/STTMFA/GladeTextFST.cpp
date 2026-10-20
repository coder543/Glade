#include "GladeTextFST.h"
#include "fst/compose.h"
#include "fst/shortest-path.h"
#include "fst/string.h"
#include "fst/vector-fst.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

struct GladeTextFST {
    std::unique_ptr<fst::VectorFst<fst::StdArc>> graph;
};
namespace {
void report(char *out, size_t capacity, const char *message) {
    if (out && capacity) std::snprintf(out, capacity, "%s", message);
}
}
extern "C" GladeTextFST *glade_text_fst_create(const char *path, char *error,
                                              size_t capacity) {
    try {
        if (!path) throw std::runtime_error("Missing text transducer path");
        auto engine = std::make_unique<GladeTextFST>();
        engine->graph.reset(fst::VectorFst<fst::StdArc>::Read(path));
        if (!engine->graph || engine->graph->Properties(fst::kError, true))
            throw std::runtime_error("Cannot read text transducer");
        return engine.release();
    } catch (const std::exception &e) { report(error, capacity, e.what()); }
      catch (...) { report(error, capacity, "Text transducer initialization failed"); }
    return nullptr;
}
extern "C" void glade_text_fst_destroy(GladeTextFST *engine) { delete engine; }
extern "C" void glade_text_fst_free(char *text) { std::free(text); }
extern "C" char *glade_text_fst_apply(GladeTextFST *engine, const char *text,
                                     char *error, size_t capacity) {
    try {
        if (!engine || !text) throw std::runtime_error("Missing text transducer input");
        if (std::strlen(text) > 131072) throw std::runtime_error("Text transducer input too long");
        fst::VectorFst<fst::StdArc> input, path;
        // Pynini's default token type is BYTE. Constructing the acceptor directly
        // treats brackets/backslashes literally, equivalent to pynini.escape.
        if (!fst::StringCompiler<fst::StdArc>(fst::TokenType::BYTE)(text, &input))
            throw std::runtime_error("Cannot encode text transducer input");
        fst::ComposeFst<fst::StdArc> lattice(input, *engine->graph);
        fst::ShortestPath(lattice, &path, 1, true);
        std::string output;
        if (path.Start() == fst::kNoStateId || path.Properties(fst::kError, true)
            || !fst::StringPrinter<fst::StdArc>(fst::TokenType::BYTE)(path, &output))
            throw std::runtime_error("Text transducer found no complete output");
        auto *result = static_cast<char *>(std::malloc(output.size() + 1));
        if (!result) throw std::bad_alloc();
        std::memcpy(result, output.c_str(), output.size() + 1);
        return result;
    } catch (const std::exception &e) { report(error, capacity, e.what()); }
      catch (...) { report(error, capacity, "Text transducer failed"); }
    return nullptr;
}

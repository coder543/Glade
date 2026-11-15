#include "STTMFA.h"
#include "decoder/training-graph-compiler.h"
#include "decoder/faster-decoder.h"
#include "gmm/am-diag-gmm.h"
#include "gmm/decodable-am-diag-gmm.h"
#include "feat/feature-mfcc.h"
#include "feat/feature-functions.h"
#include "transform/cmvn.h"
#include "hmm/hmm-utils.h"
#include "util/kaldi-io.h"
#include <atomic>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <functional>
#include <cstdio>

namespace {
using namespace kaldi;
using Arc = fst::StdArc;
using Graph = fst::VectorFst<Arc>;
struct Pronunciation {
    std::vector<int32> phones;
    float probability = 1, after = 0, before_silence = 1, before_nonsilence = 1;
};
struct Cancelled {};
std::vector<std::string> Split(const std::string &text) {
    std::istringstream input(text); std::vector<std::string> result; std::string word;
    while (input >> word) result.push_back(word);
    return result;
}
void Error(char *out, size_t capacity, const char *message) {
    if (out && capacity) std::snprintf(out, capacity, "%s", message);
}
float Cost(double probability) {
    if (!(probability > 0) || !std::isfinite(probability)) throw std::runtime_error("Invalid pronunciation probability");
    return -std::log(probability);
}
}

struct STTMFAEngine {
    STTMFAOptions options;
    kaldi::TransitionModel transitions;
    kaldi::AmDiagGmm acoustic;
    kaldi::ContextDependency tree;
    kaldi::Matrix<kaldi::BaseFloat> lda;
    std::unordered_map<std::string, int32> phone_ids;
    std::unordered_map<std::string, std::vector<Pronunciation>> dictionary;
    std::atomic<bool> cancelled{false};
    int32 silence = 1, unknown = 2;

    void check() const { if (cancelled.load(std::memory_order_relaxed)) throw Cancelled(); }
    STTMFAEngine(const std::string &directory, const std::string &dictionary_path, STTMFAOptions options)
        : options(options) {
        bool binary = false;
        kaldi::Input input(directory + "/final.alimdl", &binary);
        transitions.Read(input.Stream(), binary);
        acoustic.Read(input.Stream(), binary);
        kaldi::ReadKaldiObject(directory + "/tree", &tree);
        kaldi::ReadKaldiObject(directory + "/lda.mat", &lda);
        std::ifstream phones(directory + "/phones.txt"); std::string symbol; int32 id;
        while (phones >> symbol >> id) phone_ids.emplace(symbol, id);
        if (!phone_ids.count("sil") || !phone_ids.count("spn")) throw std::runtime_error("Missing MFA silence/unknown phone");
        silence = phone_ids.at("sil"); unknown = phone_ids.at("spn");
        std::ifstream lexicon(dictionary_path); std::string line;
        if (!lexicon) throw std::runtime_error("Cannot read MFA pronunciation dictionary");
        while (std::getline(lexicon, line)) {
            auto fields = Split(line);
            if (fields.size() < 2) continue;
            Pronunciation pron; size_t first_phone = 1;
            std::vector<float> probabilities;
            while (first_phone < fields.size() && !phone_ids.count(fields[first_phone])) {
                size_t consumed = 0;
                float value;
                try { value = std::stof(fields[first_phone], &consumed); }
                catch (...) { throw std::runtime_error("Dictionary contains a phone missing from acoustic model"); }
                if (consumed != fields[first_phone].size() || !std::isfinite(value) || value <= 0)
                    throw std::runtime_error("Invalid MFA dictionary probability");
                probabilities.push_back(value); ++first_phone;
            }
            if (probabilities.size() != 0 && probabilities.size() != 1 && probabilities.size() != 4)
                throw std::runtime_error("Unsupported MFA pronunciation probability format");
            if (!probabilities.empty()) pron.probability = std::max(0.01f, probabilities[0]);
            if (probabilities.size() == 4) {
                pron.after = probabilities[1]; pron.before_silence = probabilities[2]; pron.before_nonsilence = probabilities[3];
            }
            for (; first_phone < fields.size(); ++first_phone) {
                auto phone = phone_ids.find(fields[first_phone]);
                if (phone == phone_ids.end() || phone->second <= 0) throw std::runtime_error("Invalid MFA dictionary phone");
                pron.phones.push_back(phone->second);
            }
            if (pron.phones.empty()) throw std::runtime_error("Empty MFA pronunciation");
            dictionary[fields[0]].push_back(std::move(pron));
        }
        if (dictionary.empty() || acoustic.Dim() != lda.NumRows() || lda.NumCols() != options.num_coefficients * (options.splice_context * 2 + 1))
            throw std::runtime_error("MFA model dimensions do not match feature metadata");
        dictionary["<unk>"] = {Pronunciation{{unknown}}};
    }

    const std::vector<Pronunciation> &pronunciations(const std::string &word) const {
        auto found = dictionary.find(word);
        return found == dictionary.end() ? dictionary.at("<unk>") : found->second;
    }

    std::unique_ptr<Graph> lexicon(const std::vector<std::string> &words, std::vector<int32> &ids) const {
        auto graph = std::make_unique<Graph>();
        for (int i = 0; i < 3; ++i) graph->AddState();
        graph->SetStart(0);
        graph->AddArc(0, Arc(0, 0, Cost(1 - options.initial_silence_probability), 1));
        graph->AddArc(0, Arc(silence, 0, Cost(options.initial_silence_probability), 2));
        graph->SetFinal(1, Cost(options.final_non_silence_correction));
        graph->SetFinal(2, Cost(options.final_silence_correction));
        std::unordered_map<std::string,int32> vocabulary;
        for (const auto &word : words) {
            check();
            auto inserted = vocabulary.emplace(word, static_cast<int32>(vocabulary.size()) + 1);
            ids.push_back(inserted.first->second);
            if (!inserted.second) continue;
            int32 word_id = inserted.first->second;
            for (const auto &pron : pronunciations(word)) {
                int32 start = graph->AddState();
                graph->AddArc(1, Arc(pron.phones.front(), word_id, Cost(pron.probability) + Cost(pron.before_nonsilence), start));
                graph->AddArc(2, Arc(pron.phones.front(), word_id, Cost(pron.probability) + Cost(pron.before_silence), start));
                for (size_t p = 1; p < pron.phones.size(); ++p) {
                    int32 next = graph->AddState();
                    graph->AddArc(start, Arc(pron.phones[p], 0, Arc::Weight::One(), next)); start = next;
                }
                double after = pron.after > 0 ? pron.after : options.silence_probability;
                graph->AddArc(start, Arc(0, 0, Cost(1 - after), 1));
                graph->AddArc(start, Arc(silence, 0, Cost(after), 2));
            }
        }
        fst::ArcSort(graph.get(), fst::OLabelCompare<Arc>());
        return graph;
    }

    kaldi::Matrix<kaldi::BaseFloat> features(const float *pcm, int32 samples) const {
        check();
        kaldi::Vector<BaseFloat> wave(samples);
        // Kaldi acoustic models were trained on PCM16-scale waveforms.
        for (int32 i = 0; i < samples; ++i) wave(i) = pcm[i] * 32768.0f;
        kaldi::MfccOptions mfcc;
        mfcc.frame_opts.samp_freq = 16000;
        mfcc.frame_opts.frame_shift_ms = options.frame_shift;
        mfcc.frame_opts.frame_length_ms = options.frame_length;
        mfcc.frame_opts.dither = options.dither;
        mfcc.frame_opts.preemph_coeff = options.preemphasis;
        mfcc.frame_opts.snip_edges = options.snip_edges;
        mfcc.mel_opts.num_bins = options.num_mel_bins;
        mfcc.mel_opts.low_freq = options.low_frequency;
        mfcc.mel_opts.high_freq = options.high_frequency;
        mfcc.num_ceps = options.num_coefficients;
        mfcc.use_energy = false; mfcc.raw_energy = true;
        mfcc.energy_floor = options.energy_floor; mfcc.cepstral_lifter = options.cepstral_lifter;
        kaldi::Mfcc computer(mfcc);
        kaldi::Matrix<BaseFloat> raw;
        computer.ComputeFeatures(wave, 16000, 1.0, &raw);
        if (!raw.NumRows()) throw std::runtime_error("Audio is too short for MFA features");
        kaldi::Matrix<double> statistics(2, raw.NumCols() + 1);
        kaldi::AccCmvnStats(raw, nullptr, &statistics);
        kaldi::ApplyCmvn(statistics, false, &raw);
        kaldi::Matrix<BaseFloat> spliced;
        kaldi::SpliceFrames(raw, options.splice_context, options.splice_context, &spliced);
        kaldi::Matrix<BaseFloat> transformed(spliced.NumRows(), lda.NumRows());
        transformed.AddMatMat(1.0, spliced, kaldi::kNoTrans, lda, kaldi::kTrans, 0.0);
        check(); return transformed;
    }

    struct Decodable : kaldi::DecodableAmDiagGmmScaled {
        STTMFAEngine &engine;
        Decodable(STTMFAEngine &engine, const kaldi::Matrix<BaseFloat> &features)
            : kaldi::DecodableAmDiagGmmScaled(engine.acoustic, engine.transitions, features, 0.083333f), engine(engine) {}
        BaseFloat LogLikelihood(int32 frame, int32 index) override { engine.check(); return kaldi::DecodableAmDiagGmmScaled::LogLikelihood(frame,index); }
    };

    bool align(const float *pcm, int32 samples, const std::vector<std::string> &words, STTMFAWordSpan *spans, bool prefix = false, float beam = 10) {
        check();
        std::vector<int32> ids;
        auto lex = lexicon(words, ids);
        kaldi::TrainingGraphCompilerOptions opts;
        opts.transition_scale = 0; opts.self_loop_scale = 0;
        kaldi::TrainingGraphCompiler compiler(transitions, tree, lex.release(), {}, opts);
        Graph graph;
        if (!compiler.CompileGraphFromText(ids, &graph) || graph.Start() == fst::kNoStateId)
            throw std::runtime_error("Could not compile MFA transcript graph");
        check();
        kaldi::AddTransitionProbs(transitions, {}, 1.0, 0.1, &graph);
        auto feats = features(pcm, samples);
        Decodable decodable(*this, feats);
        kaldi::FasterDecoderOptions decode_options; decode_options.beam = beam;
        kaldi::FasterDecoder decoder(graph, decode_options);
        decoder.Decode(&decodable);
        if (!prefix && !decoder.ReachedFinal()) {
            check(); decode_options.beam = beam * 4; decoder.SetOptions(decode_options); decoder.Decode(&decodable);
        }
        const bool complete = !prefix && decoder.ReachedFinal();
        fst::VectorFst<kaldi::LatticeArc> path;
        if (!decoder.GetBestPath(&path, !prefix)) throw std::runtime_error("MFA alignment path is empty");
        std::vector<int32> alignment, output_words;
        kaldi::LatticeWeight weight;
        fst::GetLinearSymbolSequence(path, &alignment, &output_words, &weight);
        if (output_words.size() > ids.size() || !std::equal(output_words.begin(), output_words.end(), ids.begin()) ||
            (complete && output_words != ids)) throw std::runtime_error("MFA alignment changed the supplied transcript");
        std::vector<std::vector<int32>> phone_alignment;
        if (!kaldi::SplitToPhones(transitions, alignment, &phone_alignment)) {
            // A partial decoder path may stop inside its last phone. Discard
            // only that phone, and revalidate every remaining transition.
            if (complete || phone_alignment.empty() || std::any_of(phone_alignment.back().begin(), phone_alignment.back().end(),
                    [&](int32 id) { return transitions.IsFinal(id); }))
                throw std::runtime_error("MFA phone alignment is invalid");
            alignment.resize(alignment.size() - phone_alignment.back().size());
            if (!kaldi::SplitToPhones(transitions, alignment, &phone_alignment))
                throw std::runtime_error("MFA partial phone alignment is invalid");
        }
        std::vector<int32> phones, starts, ends; int32 frame = 0;
        for (const auto &phone : phone_alignment) {
            if (phone.empty()) throw std::runtime_error("MFA emitted an empty phone");
            phones.push_back(transitions.TransitionIdToPhone(phone.front())); starts.push_back(frame);
            frame += static_cast<int32>(phone.size()); ends.push_back(frame);
        }
        // Recover lexical boundaries from the exact decoded phones and original
        // pronunciations. Silence between words is not assigned to either word.
        std::fill(spans, spans + words.size(), STTMFAWordSpan{-1, -1});
        size_t target = complete ? words.size() : output_words.size();
        std::unordered_map<uint64_t,bool> failed;
        std::function<bool(size_t,size_t)> match = [&](size_t word, size_t phone) {
            check();
            while (phone < phones.size() && phones[phone] == silence) ++phone;
            if (word == target) {
                if (complete || phone == phones.size()) return phone == phones.size();
                // The label of the unfinished next word is emitted on its
                // first phone. Any remaining complete phones must be a prefix
                // of that word, never arbitrary ignored acoustic evidence.
                if (word >= words.size()) return false;
                for (const auto &pron : pronunciations(words[word])) {
                    size_t remaining = phones.size() - phone;
                    if (remaining < pron.phones.size() && std::equal(phones.begin() + phone, phones.end(), pron.phones.begin())) return true;
                }
                return false;
            }
            uint64_t key = (static_cast<uint64_t>(word) << 32) | phone;
            if (failed.count(key)) return false;
            for (const auto &pron : pronunciations(words[word])) {
                size_t end = phone + pron.phones.size();
                if (end > phones.size() || !std::equal(pron.phones.begin(), pron.phones.end(), phones.begin() + phone)) continue;
                if (match(word + 1, end)) {
                    spans[word] = {starts[phone], ends[end - 1]}; return true;
                }
            }
            failed[key] = true; return false;
        };
        bool matched = match(0,0);
        if (!matched && !complete && target > 0) {
            // The last emitted word label need not have completed its phones.
            --target; failed.clear(); matched = match(0,0);
            // Prefix decoding can traverse look-ahead word labels before all
            // their phones complete. Every retry still consumes the full phone
            // sequence, allowing only a strict prefix of the next pronunciation.
            while (prefix && !matched && target > 0) {
                --target; failed.clear(); matched = match(0,0);
            }
        }
        if (!matched || (!complete && target == 0 && !prefix))
            throw std::runtime_error("Could not recover word boundaries from MFA phone alignment (" +
                std::to_string(output_words.size()) + "/" + std::to_string(words.size()) + " words, " +
                std::to_string(feats.NumRows()) + " frames)");
        return complete;
    }
};

extern "C" STTMFAEngine *stt_mfa_create(const char *directory, const char *dictionary,
        STTMFAOptions options, char *error, size_t capacity) {
    try {
        if (!directory || !dictionary) throw std::runtime_error("Missing MFA model paths");
        return new STTMFAEngine(directory, dictionary, options);
    } catch (const std::exception &e) { Error(error, capacity, e.what()); }
    catch (...) { Error(error, capacity, "Unknown MFA initialization failure"); }
    return nullptr;
}
extern "C" void stt_mfa_destroy(STTMFAEngine *engine) { delete engine; }
extern "C" void stt_mfa_reset_cancellation(STTMFAEngine *engine) { if (engine) engine->cancelled.store(false); }
extern "C" void stt_mfa_cancel(STTMFAEngine *engine) { if (engine) engine->cancelled.store(true); }
static int32_t Align(STTMFAEngine *engine, const float *pcm, int32_t samples,
        const char *text, STTMFAWordSpan *spans, int32_t capacity, char *error, size_t error_capacity, bool prefix, float beam = 10) {
    try {
        if (!engine || !pcm || samples <= 0 || !text || !spans) throw std::runtime_error("Invalid MFA input");
        auto words = Split(text);
        if (samples <= 0 || samples > 120 * 16000 || !pcm || !engine || words.empty() || words.size() > 4096 || words.size() > static_cast<size_t>(capacity)) throw std::runtime_error("Invalid MFA word output capacity");
        if (engine->align(pcm, samples, words, spans, prefix, beam)) return 0;
        Error(error, error_capacity, "MFA returned an incomplete alignment path"); return 3;
    } catch (const Cancelled &) { Error(error, error_capacity, "MFA alignment cancelled"); return 2; }
    catch (const std::exception &e) { Error(error, error_capacity, e.what()); }
    catch (...) { Error(error, error_capacity, "Unknown MFA alignment failure"); }
    return 1;
}
extern "C" int32_t stt_mfa_align(STTMFAEngine *engine, const float *pcm, int32_t samples,
        const char *text, STTMFAWordSpan *spans, int32_t capacity, char *error, size_t error_capacity) {
    return Align(engine, pcm, samples, text, spans, capacity, error, error_capacity, false);
}
extern "C" int32_t stt_mfa_align_prefix(STTMFAEngine *engine, const float *pcm, int32_t samples,
        const char *text, STTMFAWordSpan *spans, int32_t capacity, char *error, size_t error_capacity) {
    return Align(engine, pcm, samples, text, spans, capacity, error, error_capacity, true);
}
extern "C" int32_t stt_mfa_align_wide(STTMFAEngine *engine, const float *pcm, int32_t samples,
        const char *text, STTMFAWordSpan *spans, int32_t capacity, char *error, size_t error_capacity) {
    return Align(engine, pcm, samples, text, spans, capacity, error, error_capacity, false, 40);
}

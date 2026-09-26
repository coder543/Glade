// Matched chunk benchmark against the exact CTranscribe framework used by Lexeme.
// Audio decoding and the supplied chunk plan are excluded for both backends.
#include "transcribe.h"
#include "wav.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mach/mach.h>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
static void check(transcribe_status status) {
    if (status != TRANSCRIBE_OK) throw std::runtime_error(transcribe_status_string(status));
}
static uint64_t footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS
        ? info.phys_footprint : 0;
}
static std::string json_string(const std::string &text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    out << '"';
    return out.str();
}
int main(int argc, char **argv) {
    if (argc != 5) { std::cerr << "MODEL WAV CHUNKS OUTPUT_JSONL\n"; return 2; }
    transcribe_model *model = nullptr;
    transcribe_session *session = nullptr;
    std::atomic<bool> done{false};
    std::atomic<uint64_t> peak{0};
    std::thread sampler([&] {
        while (!done.load()) {
            auto n = footprint();
            if (n > peak.load()) peak.store(n);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    int status = 0;
    try {
        std::vector<float> pcm;
        std::string error;
        if (!transcribe_cli::load_wav_mono_16k(argv[2], pcm, error)) throw std::runtime_error(error);
        std::ifstream plan(argv[3]);
        std::vector<std::pair<size_t, int>> chunks;
        size_t start, total = 0;
        int count;
        while (plan >> start >> count) {
            if (start != total || count <= 0 || start + count > pcm.size()) throw std::runtime_error("Invalid chunk plan");
            chunks.emplace_back(start, count); total += count;
        }
        if (total != pcm.size()) throw std::runtime_error("Chunk plan must cover all audio");
        transcribe_model_load_params load;
        transcribe_model_load_params_init(&load);
        load.backend = TRANSCRIBE_BACKEND_METAL;
        auto before = Clock::now();
        check(transcribe_model_load_file(argv[1], &load, &model));
        transcribe_session_params parameters;
        transcribe_session_params_init(&parameters);
        parameters.n_threads = 4;
        check(transcribe_session_init(model, &parameters, &session));
        const auto loading = elapsed(before);
        std::ofstream out(argv[4]);
        std::string expected;
        for (int run = 0; run < 4; ++run) {
            peak.store(footprint());
            before = Clock::now();
            std::string text;
            for (auto chunk : chunks) {
                transcribe_run_params options;
                transcribe_run_params_init(&options);
                options.language = "en";
                check(transcribe_run(session, pcm.data() + chunk.first, chunk.second, &options));
                if (!text.empty()) text += ' ';
                text += transcribe_full_text(session);
            }
            const auto seconds = elapsed(before);
            if (run == 0) { expected = text; continue; }
            if (text != expected) throw std::runtime_error("Unstable native transcript");
            out << std::setprecision(12) << "{\"run\":" << run << ",\"inference_seconds\":" << seconds
                << ",\"load_seconds\":" << loading << ",\"audio_seconds\":" << pcm.size()/16000.0
                << ",\"rtfx\":" << pcm.size()/16000.0/seconds << ",\"peak_footprint_bytes\":" << peak.load()
                << ",\"text\":" << json_string(text) << "}\n";
            out.flush();
            std::cout << "Run " << run << ": " << seconds << "s, " << pcm.size()/16000.0/seconds << "x\n";
        }
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; status = 1; }
    transcribe_session_free(session);
    transcribe_model_free(model);
    done.store(true);
    sampler.join();
    return status;
}

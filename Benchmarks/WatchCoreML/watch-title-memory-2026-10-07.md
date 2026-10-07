# Watch title memory — October 7, 2026

WatchOS terminated LexemeWatch during title generation at its 300 MiB client
footprint limit. The interrupted phase report shows that speech processing had
finished and unloaded its models: app footprint was 53.5 MiB, with zero neural
ledger attribution before titling. The OS kill report identifies the installed
binary. The half-second app sampler missed the terminal allocation peak.

The selected SwiftLlamaCPP Watch configuration disables CPU weight repacking
(`use_extra_bufts=false`) and keeps the GGUF's original mapped tensors. The
previous configuration allocated a 206.62 MiB private repacked weight buffer
alongside the mapped model. macOS and iOS retain their existing behavior.
The model, 1,024-token context, F16 KV, 128-token batch/microbatch, required tool
call and sampling settings are unchanged.

## Physical Watch qualification

Apple Watch Ultra 4, watchOS 27.0.1 (24R365), CPU/Accelerate, two threads.
The benchmark remained in the foreground, with nominal thermals throughout.
All four supplied-text title checks returned one valid tool call without an
ordinary text response. The original mapped weights are not requantized.
Generated titles can differ because the CPU kernels change arithmetic order.

| Measurement | Repacked weights, earlier check | Original mapped weights |
| --- | ---: | ---: |
| Artificial client-memory reserve | 32 MiB | 64 MiB |
| Lifetime peak app footprint, including reserve | 287.5 MiB | **169.8 MiB** |
| Largest sampled app footprint | 283.8 MiB | 137.0 MiB |
| Model-buffer accounting, including mapped storage | 411.2 MiB | 206.9 MiB |
| 128-token prefill, median | 229.3 tok/s | 149.8 tok/s |
| 512-token prefill, median | 222.2 tok/s | 149.0 tok/s |
| 960-token prefill, median | 218.7 tok/s | 144.6 tok/s |
| 10-token decode, median | 55.1 tok/s | 47.0 tok/s |
| 64-token decode, median | 54.6 tok/s | 46.2 tok/s |
| Long title, 839 note / 959 prompt tokens | 5.10 s | 7.37 s |

The reserves differ deliberately: the new check leaves substantially more
headroom even with a larger artificial app allocation. Model-buffer accounting
is not physical residency. The lifetime peak also includes the preceding CPU
speech-decoder release control; it is an upper bound for these title workloads.

The speech control keeps unloaded Nemotron/Parakeet V2 runtime wrappers alive
and verifies their CPU decoders are released. It does not run their Core ML
graphs or reproduce the complete LexemeWatch recording pipeline. These results
qualify the title runtime with a memory reserve, rather than every possible
note/library state.

LexemeWatch also preserves its most recent unfinished final-processing report
before a retry replaces the current diagnostic. A later cancellation or
successful run no longer erases that interrupted pass's last phase.

Private OS reports and raw benchmark evidence are retained outside Git under
`/Volumes/aiscratch/sttcoreai-work/experiments/watch-title-crash-2026-10-07/`.

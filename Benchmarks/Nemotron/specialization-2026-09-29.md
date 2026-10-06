# Nemotron English specialization by shape count

Measured on a 16 GB M3 MacBook Air, macOS 27.0.1 (26A434), using public
`AIModelCache.deleteEntry(for:options:)` on each tested bundle's three graph
assets with ANE preference. The harness verified each cache entry was absent.
Every observation used a fresh process, sequentially specialized all assets,
and loaded every exported function. Three repetitions used rotating bundle
order. Fresh-process cached reloads were separate observations.

| Bundle | Update lengths | Median preparation | Observed range | Median cached reload |
| --- | --- | ---: | ---: | ---: |
| Published single | 1,120 ms | 25.004 s | 24.438–25.235 s | 26.0 ms |
| Matched single export | 1,120 ms | 26.753 s | 26.693–27.017 s | 26.5 ms |
| Dual | 160 and 1,120 ms | 51.507 s | 51.350–52.061 s | 31.8 ms |
| Quad | 80, 160, 560 and 1,120 ms | 102.566 s | 102.317–121.069 s | 46.2 ms |

Median encoder preparation was 24.295 / 26.074 / 50.455 / 100.751 seconds,
respectively. Subsampling and decoder together took under two seconds for
all variants. The first quad preparation took 121.069 seconds; subsequent
public-cache-cleared repetitions took 102.317 and 102.566 seconds. Public
cache deletion is **not an OS-wide cold boot** and need not invalidate
lower-level compiler caches. These measurements do not identify the reason
for that first-trial difference. All trials began and ended at nominal
thermal state.

Weights are shared across entrypoints, but compilation cost grows roughly
with encoder shape count. All three `.aimodel` assets change when shapes are
added: subsampling produces different frame counts, the encoder processes
different query counts, and the decoder's batched joint projection scores
different counts. The recurrent part itself is unchanged. Vocabulary,
embeddings, mel filters and window data are unchanged.

Every asset's compiler manifest marked every function fully ANE, with no GPU
activity. This is compiler-plan evidence, not a new hardware execution trace.
All 20 quad entrypoints also executed successfully with finite zero-input
outputs. The 160 ms and 1.12 s paths in the quad bundle matched their dual-bundle
controls exactly on the public 20-second JFK excerpt: final transcript,
token IDs, emission frames, and every partial. This does not constitute
complete streaming qualification of the 80 ms and 560 ms modes.

The matched exports use the same checkpoint and authoring configuration;
the additional published single control distinguishes re-export differences
from shape-count differences. See [compact observations and graph hashes](specialization-2026-09-29.json).
Raw measurement reports are archived under
`/Volumes/aiscratch/sttcoreai-work/archives/local-cleanup-2026-10-03/reports/nemotron-preview-2026-09-29/`.

```sh
python3 Benchmarks/Nemotron/measure_specialization.py \
  --executable .build/out/Products/Release/nemotron-coreai-bench \
  --root /path/to/variants --output /path/to/new-results \
  --names single-matched dual quad baseline --rounds 3
```

No global caches were cleared. Quad remains an unpublished experiment.

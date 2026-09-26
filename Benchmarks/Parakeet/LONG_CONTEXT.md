# Five-minute full-context experiment

M3 MacBook Air, 16 GB, macOS 27 build 26A428, September 26, 2026.
The audio is the same 1,095.320125-second JFK recording used by the short-chunk
benchmark. Five-minute boundaries are exactly `[0, 4800000, 9600000, 14400000]`
samples, with lengths `[4800000, 4800000, 4800000, 3125122]` at 16 kHz.
Every sample is retained, with no overlap or merging heuristic.

## Separate implementation

The short bundle uses 192 encoder positions and full finite Fourier relative
attention. The long bundle uses 3,776 positions (3,750 valid for five minutes)
and the original complete 1,024-coordinate sinusoidal basis. All 24 encoder
layers attend over the entire chunk. GLU projections are split into value and
gate projections, preserving the original output-row quantization groups.

The initial dense subsampling graph failed ANE placement. Its first convolution
alone has about 495 MB of FP16 output at this length. The replacement tiles only
the local convolutional subsampler, using 192-position tiles with an eight-mel-
frame halo on either side. Normalization still uses the whole audio chunk, and
the assembled features still enter one full-context encoder call. The encoder
asset is byte-for-byte the same in the dense and tiled subsampling controls.

Authoring parity against the independent FP32 encoder is relative RMS
`1.36654e-5`. Tiled versus dense FP32 subsampling is `5.28363e-8`. Native tiled
subsampling has `0.012733` relative RMS versus FP32 after W8A16 conversion.
The three complete native CPU-decoder runs retained identical tokens to the
dense-subsampling control and to separate-chunk decoding.

Instruments confirms eight ANE predictions for the eight subsampling/encoder
calls in a complete C4 run, with zero target-process GPU intervals. Each graph
scope contains ANE activity. Concurrent scope overlap makes summed per-stage
hardware times nonadditive; the union of ANE prediction intervals is 5.015 s.
The CPU decoder remains on the CPU. Compiler flags are not the sole placement
evidence for this result.

## Warm performance and memory

Prepared-runtime wall time includes frontend, subsampling, encoder and decoder;
it excludes reading the file, chunk planning, preparation and warmup. Each row
uses three complete runs, normal thermal state. Memory is the largest sampled
simultaneous `client_footprint + neural_nofootprint_total`, sampled every 20 ms;
it excludes unattributed system/compiler allocations. It is not client RSS.

| Configuration | Median seconds | Realtime factor | Peak measured GB |
| --- | ---: | ---: | ---: |
| 15 s, four concurrent encoders, ANE decoder batch 128 | 1.928 | 568.1x | 0.937 |
| 300 s, dense subsampling fallback, serial encoder, CPU decoder | 7.493 | 146.2x | 2.367 |
| 300 s, tiled subsampling, serial encoder, CPU decoder | 7.071 | 154.9x | 1.102 |
| 300 s, tiled subsampling, four concurrent encoders, CPU decoder | 6.926 | 158.1x | 1.112 |
| 300 s, tiled subsampling, four concurrent encoders, ANE decoder | 7.278 | 150.5x | 1.626 |

The ANE decoder rounds to its smallest 16-lane graph for only four independent
utterances. It loses to the CPU here, despite winning on the 74 short chunks.
It changes tokens in the final long chunk relative to separate FP32 decoding;
all repeated runs are stable. CPU decoding is the preferred long configuration.

The refreshed short timing is consistent with the earlier five-run 1.898-second
result. Its known FP16 decoder differences remain the same three short chunks.
Keep the short bundle: this experiment is not an automatic production-default
change.

## Quality scope

Using the pinned `stt-bench-matrix` reference and the same scoring script:

| Native configuration | Whisper normalization | Benchmark normalization |
| --- | ---: | ---: |
| 15-second winner | 79 / 2,220 = 3.56% | 94 / 2,219 = 4.24% |
| Five-minute, CPU decoder | 44 / 2,220 = 1.98% | 53 / 2,219 = 2.39% |
| Five-minute, independent FP32 source | 44 / 2,220 = 1.98% | 53 / 2,219 = 2.39% |

This is a substantial improvement on this recording, not a general accuracy
claim. Chunk size also changes normalization statistics, padding and recurrent
decoder reset points, so the difference cannot be attributed exclusively to
attention context. Native and FP32 raw tokens match in three of four chunks;
the last chunk differs but both normalizers give the same error counts. The
independent long-chunk FP32 reference and runtime trace are recorded with the
machine-readable report.

See [`long-context-2026-09-26.json`](long-context-2026-09-26.json) for every run,
memory phase, token digest, score and placement summary. Raw reports and the
separate portable long bundle are archived with the [AoT records](../AOT.md).

## Reproduction

Export commands and mathematical details are in
[`Models/Parakeet/README.md`](../../Models/Parakeet/README.md).

```sh
python3 Benchmarks/Granite/run_clean.py .build/release/parakeet-coreai-bench \
  --model LONG_BUNDLE --audio JFK.wav --output long.json --runs 3 --profile \
  --chunk-seconds 300 --batch 4 --decoder cpu --encoder-concurrency 4
```

Trace a separate warmed run with `Benchmarks/Granite/record_placement.py`;
traced time must not be mixed into the ordinary timing median.

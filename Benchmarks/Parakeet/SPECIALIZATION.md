# Parakeet preparation timing scope

M3 MacBook Air, macOS 27 build 26A428, September 26, 2026.

| Source bundle | First observed preparation | Next cached process |
| --- | ---: | ---: |
| V2 fast, 192 positions, Fourier relative attention | 32.991 s | 0.0596 s |
| V3 fast, 192 positions, Fourier relative attention | 38.236 s | 1.447 s |
| V2 quality, 3,776 positions, sinusoidal relative attention | 607.479 s | 0.0367 s |
| V2 quality, 256/3,776 positions | 694.795 s | 0.0364 s |
| V2 quality, 768/2,272/3,776 positions | 1,015.077 s | 0.0382 s |

These are observations, not a controlled claim about fully cold compilation.
The stopwatch surrounds the entire `runtime.prepare()` call, including Core AI
model construction and named-function loading. CPU sidecar reads, file decode,
chunk planning, warmup and transcription are outside this preparation scope.
A separate fresh-process CLI measurement includes those additional costs.

The V3 fast breakdown spends 35.087 s constructing its encoder `AIModel` and
1.569 s constructing its subsampler. The V2 three-shape quality breakdown spends
949.057 s constructing the encoder and 65.999 s constructing the subsampler.
Subsequent named-function loads take milliseconds. Thus the main delay precedes
inference and is not serial audio processing or deferred compilation of a
function on its first inference call.

Shared learned weights keep source size small, but do not make new static shapes
free to specialize. One- and three-minute shapes add 3,040 sequence positions
versus 256 for the 20-second experiment (11.875 times as many), and approximately 88 times
as many square attention-matrix elements. These are graph-size comparisons,
**not a model for compiler runtime**. Fast versus quality also changes the
relative-attention representation and decoder placement, so it is not an
isolated maximum-duration comparison.

A Core AI cache miss does not establish the state of every underlying ANE cache.
The native benchmark supports `--respecialize` to delete only the bundle's public
Core AI cache entries before measuring. It records this in the report. Do not
silently label ordinary first observations as clean-install times.

Apple documents that model loading specializes portable source assets and caches
the result, and that Instruments separates specialization, loading, setup and
inference. The V3 three-shape attempt was stopped after roughly 15 minutes when
local storage was exhausted. Its parallel Instruments recording left a 16.5 GB
temporary trace; the recording was stopped and that file removed. The entire
attempt is invalid for preparation timing and produced no inference result.
Compiler internals should not be inferred from these elapsed times alone.

The replacement 45-second/four-minute experiment uses 576/3,008 positions,
invalidates only its public Core AI cache entries, and measures preparation
without Instruments. A lightweight disk check aborts before less than 6 GiB
remains. Export, specialization, native measurements and reference evaluation
run sequentially. The underlying private ANE cache remains unobservable.

- [Managing specialization and caching](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching)
- [Core AI Instruments guide](https://developer.apple.com/documentation/coreai/analyzing-model-runtime-performance-with-instruments)

`expectFrequentReshapes` is not an ANE compile-time optimization we can currently
recommend: the earlier dense-convolution probe changed from 90 ANE predictions
and zero GPU intervals to zero ANE predictions and 90 GPU intervals when enabled.
It remains disabled. See [the API investigation](../Granite/COREAI_APIS.md).

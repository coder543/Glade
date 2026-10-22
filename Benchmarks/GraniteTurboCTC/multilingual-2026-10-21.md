# Granite Speech 5.0 TurboCTC multilingual qualification

October 21, 2026.

The new IBM checkpoint is `1dd23f46f6d4e6eae2531982ba2e33220086dd97`.
It supports English, French, German, Spanish, Portuguese, Italian and Japanese,
with native capitalization and punctuation. It uses a SentencePiece-style BPE
byte-fallback decoder rather than the preceding English tokenizer. The graph
geometry remains unchanged: one fused 16-layer W8A16 asset, FP16 convolution
output/relative-position weights, Fourier relative attention and one 3,072-frame
capacity. No attention context or input audio is discarded.

M3 MacBook Air, 16 GB, macOS 27.0.1 build 26A434, Release Swift 6.4. Five
warm runs each include CPU features, graph execution and CTC/tokenizer decoding;
file reading, quiet-boundary chunk planning and preparation are excluded.
Two chunk predictions may be in flight within one recording request.

| Input | Median time | RTFx |
| --- | ---: | ---: |
| 20-second JFK excerpt | 0.12764 s | 156.7× |
| Full JFK, 1,095.320125 seconds | 2.45947 s | 445.3× |

The full-file times are 2.480544, 2.459472, 2.454579, 2.460870 and 2.455966
seconds. All five transcripts are identical and reported thermals remain nominal.
Every sample is preserved in the same 21 contiguous chunks for FP32 and Core AI.
Whisper-normalized WER is **54/2,220 (2.43%)** versus **53/2,220 (2.39%)**
for the original Transformers 5.16.1 FP32 model. The benchmark's simpler
normalization yields 60/2,219 versus 59/2,219. This is one English recording,
not a general accuracy evaluation. The FP32 graph rewrite had exact frame-ID
parity before conversion on the 20-second calibration clip.

On Mac, seven separate synthetic clips exercise the new languages. Five converted
transcripts match FP32 exactly. French differs in punctuation and German in
capitalization; all seven match when retaining Unicode letters and numbers
after case folding. The Japanese source itself makes a word error on its clip;
matching that output establishes conversion parity, not recognition correctness.

A separate warmed full-file capture records 21 ANE predictions, each uniquely
contained in one of the 21 target stage signpost intervals, with **zero target
GPU intervals**. Core AI's ODIEProfile table was empty, so attribution uses the
runtime's own stage signposts plus ANE hardware intervals. This demonstrates
ANE execution, not arithmetic utilization. Instrumented timings are excluded
from the performance table.

First observed preparation took **95.90 seconds**; cached preparation of the
same packaged bytes took **0.070 seconds**. Related compiler caches were not
cleared, so this is not a guaranteed pristine-system cold compilation time.
The maximum sampled client process footprint across the full-file passes was
**862,291,360 bytes**; this excludes ANE driver/service allocations and is not a
total device-memory measurement. The fixture-free bundle is approximately
**510.6 MB** before repository README additions.

## iPhone qualification

iPhone 15 Pro Max, iOS 27.0.1 build 24A446, Release runtime. Three warm passes
use the public `STTRecordingTranscriber`; unlike the Mac timer, these include
bounded WAV reading/conversion and quiet-boundary planning as well as features,
model execution and decoding. The warmup uses the 20-second excerpt. All passes
remain foregrounded at reported fair thermal state, with low-power mode off.

| Input | Median time | RTFx |
| --- | ---: | ---: |
| 20-second JFK excerpt | 0.14156 s | 141.3× |
| Full JFK | 3.68444 s | 297.3× |

Full-file passes take 4.811337, 3.684443 and 3.606226 seconds; short passes take
0.149266, 0.141555 and 0.140860 seconds. They retain every sample and the same
21 chunk boundaries as the Mac/source comparison. The phone's transcript is
stable across repetitions and scores **54/2,220 (2.43%)** under Whisper
normalization, also 60/2,219 under the benchmark normalization. Mac and phone
have some different tokens, despite matching aggregate WER.

First observed preparation takes **105.65 seconds**; a separate cached load
takes **0.092 seconds**. The copied runtime files are verified against the
host's measured byte counts and SHA256 values before inference. The peak sampled
client footprint is **872,974,320 bytes** during the first full pass; it excludes
external driver allocations. No unrelated model or shared cache is replaced.

A separate Instruments-launched full-file capture includes both full-recording
warmup and Run 1. Analysis explicitly selects **Run 1**, with 21 stage calls,
21 unique ANE predictions, ANE coverage for all calls and zero target GPU
intervals. Instrumented timing is excluded from the table. The trace driver now
carries the chosen signed application identity through preparation and tracing,
and rejects a warmup-only recording rather than labeling it as a measured pass.

The raw reports, input hashes, compiler/binary identities, source patch, exact
scorers and placement interval exports are retained in AITracker. The seven
language clips and original per-clip results are grouped in one dataset.

[Machine-readable qualification record](multilingual-2026-10-21.json).

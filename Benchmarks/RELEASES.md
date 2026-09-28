# Public source-asset releases

Updated September 27, 2026. Physical M3 MacBook Air, 16 GB, macOS 27 (26A428).
All artifacts use public Apple Core AI interfaces. Source `.aimodel` assets
specialize on the device; `.aimodelc` files are deliberately excluded because
our successful offline builds did not demonstrate a significant first-load
benefit. [AoT evidence](AOT.md).

Public packaging removes authoring source locations and checks that graph
signatures and operation statistics stay identical. Runtime sidecars, model
licenses, attribution and SHA-256 inventories are retained. No source code,
reference tensors, audio or instrument traces are included in the model repos.

| Model | Public repository | Pinned commit |
| --- | --- | --- |
| Granite 5.0 TurboCTC | [coder543/granite-speech-5.0-470m-turboctc-coreai](https://huggingface.co/coder543/granite-speech-5.0-470m-turboctc-coreai) | `ac4a39c1bb2c4312bfa8f8887b39231c48a056a5` |
| Cohere Transcribe | [coder543/cohere-transcribe-coreai](https://huggingface.co/coder543/cohere-transcribe-coreai) | `5277734f3a59cb6997caea8b05451191d518d775` |
| Nemotron English, 1.12s | [coder543/nemotron-speech-streaming-en-0.6b-coreai](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-coreai) | `87cff932fee0549a495b7e177c04478c9fe62f28` |
| Nemotron 3.5 Multilingual, 1.12s | [coder543/nemotron-3.5-asr-streaming-0.6b-coreai](https://huggingface.co/coder543/nemotron-3.5-asr-streaming-0.6b-coreai) | `1013e47d6ef04437298775550eda616d13852f0f` |

HF CLI verified all 8 Granite 5 files and all 33 Cohere files against the pinned
remote commits. The only remote file absent locally is HF's `.gitattributes`.
The releases are approximately 509 MB and 2.24 GB, respectively.

Parakeet V2 fast and quality are published at
[coder543/parakeet-v2-coreai](https://huggingface.co/coder543/parakeet-v2-coreai),
revision `a2bf033b82f0c6f019b4e1b70a0f0398dc7af32e`, under CC-BY-4.0.
All 42 distributed files match their remote sizes and Git/LFS hashes. Fast
payloads are unchanged. Quality shares weights across 45-second/four-minute
shapes, using exact tiled subsampling and the numerically checked SiLU expression.
Three short/full runs preserve tokens and word timings, with nominal thermals.
Medians are 0.153 s / 6.257 s; observed first preparation is 362.07 s and cached
loading 0.041 s. Whisper-normalized WER is 45/2,220 versus 46/2,220 for the
independent FP32 source on identical four-minute cuts. Both shapes pass the
short numerical fixture at 2.04% relative RMS; all ten full-recording graph
calls contain ANE predictions and no target GPU intervals were recorded.
CPU decoding is intentional. The CLI and library read the 15/240-second
policies from the bundles. [Quality qualification](Parakeet/v2-quality-release-2026-09-27.json).

Parakeet V3 fast and quality are published at
[coder543/parakeet-v3-coreai](https://huggingface.co/coder543/parakeet-v3-coreai),
revision `3bb52787a26e0c4fed2000949bb5682f822497f6`, under CC-BY-4.0.
All 42 distributed files match the remote sizes and Git/LFS hashes. Three-run
short/full medians are 0.129 / 1.942 s for fast and 0.189 / 7.973 s for quality.
Whisper-normalized full-recording WER is 79/2220 and 81/2220, respectively;
independent FP32 source runs on identical cuts score 77/2220 and 96/2220.
Both bundles reproduce source tokens on German and Ukrainian fixtures. Native
encoder errors span 2.33–3.60% across the fixtures, and full-recording frontend,
subsampling and encoder outputs are finite. Both quality shapes agree exactly
on valid positions of the short fixture. Its host restores the amplitude by
`subsampling_output_scale = 16` between subsampling and encoder graphs.
This avoids FP16 overflow without changing the encoder or discarding audio.
All 148 fast and ten quality encoder/subsampling intervals contain ANE
predictions; fast decoding adds 94 ANE predictions, while quality uses CPU
decoding. Both bounded traces have zero target-process GPU intervals.
Fast preparation with specialization was observed at 33.89 s. Quality's exact
distributed encoder and subsampling hashes took 331.80 s and 31.91 s in separate
processes; their sum is not a single cold whole-bundle measurement. Cached loads
are 0.10–0.21 s / 0.02–0.05 s. Active caches were preserved.
[Complete qualification](Parakeet/v3-release-2026-09-27.json).


Cohere's complete published-bundle preparation was remeasured with all seven
public Core AI cache entries invalidated: **180.475 s**, followed by **0.1096 s**
in a new cached process. All short-clip tokens reproduce prior qualification;
these preparation timings exclude warmup and transcription. See the
[raw first/cached reports](Cohere/published-preparation-2026-09-26.json).


Granite 5.0 publishes one 3,072-frame graph with combined GLU projections and
shared self-conditioning/final CTC weights. The packaged source passed five short
and five full Mac runs with identical tokens and boundaries to the previous
qualified result. Word timings are stable, ordered, bounded and text-preserving.
Mac medians are 0.123 s / 2.433 s, with 90.5 s observed preparation and 0.037 s
cached loading. Five phone runs have a 2.984 s median, exact token parity, and a
complete 21-prediction ANE / zero-GPU trace. Phone preparation was 95.2 s;
related graph caches may have been reused. Public packaging preserves graph
signatures and operation statistics but changes artifact identity.
The four-configuration ablation favors retaining shared vocabulary constants:
split-GLU and separate head projections do not improve measured inference
meaningfully, while the separate head stores another 16.8 MB of INT8 weights.
[Qualification and comparison](GraniteTurboCTC/iphone-ablation-2026-09-27.json).


Both Nemotron releases use W8A16 encoders, FP16 causal subsampling and FP16 ANE
recurrent/vocabulary decoder functions. All 18 files per repository were checked
against the pinned remote revision using file sizes and LFS SHA-256 / Git blob
SHA-1. `.gitattributes` is the only additional remote file. English is under the
NVIDIA Open Model License; multilingual is under OpenMDW-1.1. Public cards report
source WER, preparation, cached loading, full and short inference, and bounded
placement checks. iPhone 15 Pro Max medians are 18.894 s / 21.785 s on the full
recording (English / multilingual), with encoder and predictor ANE placement and
zero target GPU intervals. The tiny English standalone joint has sparse hardware
coverage; its every-call placement is not established. Phone transcripts are
checked against the Mac and scored separately when they differ. Power is unmeasured. The earlier
English CPU runtime remains a performance control; it is not the shipping decoder
selection. [Packaged qualification](Nemotron/release-qualification-2026-09-27.json).

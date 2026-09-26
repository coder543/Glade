# Public source-asset releases

September 26, 2026. Physical M3 MacBook Air, 16 GB, macOS 27 (26A428).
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
| Granite 5.0 TurboCTC | [coder543/granite-speech-5.0-470m-turboctc-coreai](https://huggingface.co/coder543/granite-speech-5.0-470m-turboctc-coreai) | `bbf9015e913ca3236e0ce11dbbcdedc904b0cf74` |
| Cohere Transcribe | [coder543/cohere-transcribe-coreai](https://huggingface.co/coder543/cohere-transcribe-coreai) | `5277734f3a59cb6997caea8b05451191d518d775` |

HF CLI verified all 8 Granite 5 files and all 33 Cohere files against the pinned
remote commits. The only remote file absent locally is HF's `.gitattributes`.
The releases are approximately 526 MB and 2.24 GB, respectively.

Parakeet V2 fast and quality are published at
[coder543/parakeet-v2-coreai](https://huggingface.co/coder543/parakeet-v2-coreai),
revision `3f3de0108c62368132a2fa437c2a573db8b9ebe0`, under CC-BY-4.0.
Every full-recording token matches the corresponding prior winner after debug
stripping (74 fast chunks, four quality chunks). Five/three short runs and three
long runs are stable and report normal thermals. Whisper-normalized WER remains
79/2,220 for fast and 44/2,220 for quality. Runtime profiles preserve the fixed
15/300-second chunk policies in the ordinary library and CLI.

Native V3 qualification and an additional short-shape quality experiment are
in progress. The published quality bundle currently has one five-minute shape.


Cohere's complete published-bundle preparation was remeasured with all seven
public Core AI cache entries invalidated: **180.475 s**, followed by **0.1096 s**
in a new cached process. All short-clip tokens reproduce prior qualification;
these preparation timings exclude warmup and transcription. See the
[raw first/cached reports](Cohere/published-preparation-2026-09-26.json).


Granite 5.0 publishes one 3,072-frame graph with split GLU and partitioned
vocabulary projections. The packaged source passed five short and three full
Mac runs with identical tokens and chunk boundaries to the previous qualified
Mac result. Word timings remain ordered, bounded and text-preserving. Mac
medians are 0.119419s / 2.411510s, with 87.893s observed preparation and 0.017s
cached loading. The phone graph runs at a 3.787s median and has a complete
21-prediction ANE / zero-GPU trace. The source and packaged graph signatures
and operation statistics match after debug removal. The phone's 113.403s
preparation followed related graph tests; it is not a proven pristine-cache
measurement. Full evidence is in
[the phone report](GraniteTurboCTC/iphone-placement-2026-09-26.json).

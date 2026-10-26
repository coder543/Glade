# Qwen3-ASR-1.7B

This recognizer has its own autoregressive runtime. It shares Qwen's unchanged
audio frontend mathematics with the forced aligner, while preserving the ASR
prompt, vocabulary head, EOS rules and each utterance's complete KV history.
Qwen documents a native maximum of **20 minutes per inference** in its
[technical report](https://arxiv.org/html/2601.21337v1#S2.SS3).
The selected distribution uses 30-second chunks and eight independent decoder
lanes. Its source and phone comparisons qualify that chunking policy; they do
not establish parity with native whole-recording recognition. The longer-context
designs below remain experiments and are excluded from this distribution.
`reference.py` strictly maps the original Qwen checkpoint into the official
native Transformers configuration. It checks every tensor name and every value
of the tied embedding/head weights. Decoder-only experiments skip loading the
unused audio weights; equality checks use bounded blocks.

## Authoring and correctness

Create an FP32 fixture with `fixture.py`, then use `export.py` to author the
independent CNN/audio encoder, text stages and vocabulary head. Default text
stages contain seven of the model's 28 layers unless overridden. The selected
distribution uses `--layers-per-stage 2 --text-block-size 64`: fourteen smaller
assets share projection weights across prefill and decoder entrypoints. The
64-position projection tile does not truncate attention history. This layout
uses ANE preference and does not support the explicit GPU decoder override.
Weight-only INT8 quantization uses FP16 activations. The gated MLP shifts scale
into its down-projection weights to
avoid FP16 intermediate overflow without changing the mathematical product.

The host stores one embedding table and transfers only the winning vocabulary
partition and offset back from Core AI. The pair represents every token exactly;
a global token ID would lose information if converted to FP16.

`qualify_decoder.py` checks teacher-forced hidden states, both new KV tensors in
every layer, and the exact vocabulary decision against native Transformers.
Use varied prefix lengths and a 500-position prefix with at least 14 steps to
exercise the 512-to-1024 context transition. `check_native.py` compares native
frontend/audio/prefill captures. Full recordings and multilingual samples are
separate source/native checks; numerical authoring parity alone does not
qualify quantized accuracy.

The selected two-layer, 30-second distribution passed the complete Moon-speech
regression: 42.844 seconds at the three-run median on M3, with 3.42 GB combined
peak memory. All repetitions have stable token sequences; Whisper-normalized
text matches the prior qualified reference. A short Mac hardware trace covers
all 722 expected calls, each with ANE predictions and no target GPU intervals.
See the [distribution card](../Distribution/qwen3-asr-card.md) for current phone
measurements, first/cached preparation and the optional alignment cost.

## Earlier runtime experiments

ANE graphs use channels-first projections and independent spatial lanes for
batched decoding. Each call returns only newly computed KV entries. Compact
cache mode appends them immediately after each lane's valid prefix, starting at
512 positions and expanding to 1024 when needed. Expansion preserves every
entry; attention never discards history. Metadata supplies shapes, cache layout,
prompt conventions, language hints and EOS IDs.

The initial eight-lane ANE pass processed the 18:15 Moon speech in 50.99 seconds.
Compact caches reduced that to 39.91 seconds with identical tokens in all 37
chunks, while sampled client-plus-ANE memory fell from 6.15 to 5.47 GB. These are
three-run warmed medians on the base M3; file I/O and preparation are excluded.
The official BF16 Transformers/MPS reference took 204.60 seconds in one measured
full pass. All three scored 61/2,220 errors (2.75%) under Whisper normalization.
This recording does not establish a general accuracy ranking.

Separating past/current cache attention and grouping Q/K normalization together
did not materially improve full-recording speed. A GPU preference on the ANE
graph layout was much slower; it is not a test of an optimized GPU decoder.
`gpu.py` instead tests Linear projections, fused QKV and native SDPA, while
keeping ANE prefill and compatible readonly cache I/O. Wider ANE batches and
this GPU-specific design remain experiments until native qualification.

The compact assets expose two additional decoder entrypoints per text file.
Observed text preparation rose from roughly 55 to 87 seconds per asset. First
specialization, cached load and warmed inference must be recorded separately.
Neither accelerator preference nor low latency alone proves ANE placement;
use a bounded hardware trace before publishing that claim.

### Long-context qualification

The four-minute experiment uses a 4096-position prefill and 4096/8192-position
single-lane caches. Its initial combined text assets took about 23 minutes to
prepare on M3 and failed native decoding correctness. Active prefill outputs and
KV prefixes match the working short export; the failure first appears in cached
attention scores. A one-layer control passes with 4095 past positions and fails
with 4096 or 8192. Changing softmax layout does not address it.

`--split-cache-attention` avoids concatenating the full past KV tensors with the
new position. Past/current scores still share one exact softmax, and their value
products are added without truncating history. One- and seven-layer long-cache
controls pass with this formulation and have fully-ANE cached placement metadata.
The complete short runtime preserves the FP32 fixture's 44 token IDs. Two full
Moon-speech passes have identical tokens and finish in 166.32/166.59 seconds,
with nominal thermals. The BF16 Transformers/MPS source with the same four-minute
cuts takes 448.14 seconds. Hardware placement is verified for the shared-block
configuration described below.

On this recording, Whisper-normalized WER changes from 61/2,220 (2.75%) for the
30-second/eight-lane baseline to 54/2,220 (2.43%). Benchmark normalization instead
gives 99/2,219 (4.46%) and 100/2,219 (4.51%), respectively. This small,
normalization-dependent difference does not establish a general quality gain.
The same-cut source scores 52/2,220 (2.34%) and 82/2,219 (3.70%) under the two
normalizers. Native and source tokens differ in all five chunks; after Whisper
normalization, three chunk transcripts match and the other two differ by one
word each. Numerical quantization and formatting differences must not be
reported as exact source-token parity.
The four-minute prototype spends 130.67 seconds in decoder stages, 14.63 in the
vocabulary head and 13.88 in prefill. It decodes one segment at a time, so the
4.2x runtime difference includes the loss of eight-lane weight reuse.

`--decoder-only` exports independent decoder assets. Optional
`text_decoder_assets` metadata maps each text stage to its decoder asset, allowing
unchanged prefill assets and specializations to be reused during experiments.
Combined assets remain supported. Both phases stay resident; this does not add
recording-wide phase switching or a spool. Source packaging and total memory
must be measured before selecting a distributed bundle. The reuse experiment
retains the original combined prefill assets, including their unused decoder
weight banks, alongside the new decoder-only assets. Its 7.58 GB peak client
plus ANE attribution therefore includes avoidable duplication. It is not a
shipping layout or a minimum memory requirement.

`probe_chunked_prefill.py` tests a smaller fixed query block with complete
readonly past KV. Its reference checks cover the first block, a middle block
and the partially filled final block of an independently captured FP32 prompt.
The optional `text_block_size` runtime metadata selects this schedule. Neither
audio nor text context is truncated. The initial 64-position version uses the
same graph for prefill and one-token decode; only the first query is consumed
during decode, so the other queries are extra work rather than useful ALU
utilization.

The complete 64-position experiment prepares its four new text assets in
94.39 seconds (94.64 seconds for the runtime, with the unchanged encoder/head
already cached). The previous dense design spent 1,382.57 seconds on text assets
under the same cache conditions. Short inference takes 2.984 seconds. Full
inference takes 181.98 seconds after a 184.90-second warmup, with a 2.89 GB peak
client-plus-ANE footprint and nominal thermals. All five chunk token sequences
match the previous four-minute runtime exactly. A bounded hardware capture
contains all 484 short-run graph scopes, each with an ANE prediction, and no
target GPU intervals.

`probe_shared_batch.py` tests five independent long-cache decode lanes while
retaining the prefill projection width. Native correctness, compiled-weight
sharing and complete-recording batching are separate qualification steps.
The complete five-lane runtime prepares in 226.18 seconds, including 221.17
seconds for the four new text assets and 4.87 seconds for the changed head;
unchanged audio assets reuse their existing cache. Cached loading takes about
0.08 seconds. Loading additional decode functions leaves each text asset's
ANE weight allocation unchanged, confirming sharing in the full export too.

Five simultaneous four-minute segments finish the full speech in 111.42 seconds
for warmup and 110.17 seconds for the measured pass, with nominal thermals.
Every chunk's token IDs match the single-lane result exactly. Peak simultaneous
client-plus-ANE attribution is 5.42 GB. This includes a 2.35 GB five-lane KV cache
and a reusable 470 MB single-lane prefill cache. Prefill takes 12.69 seconds,
decoder stages 87.32 seconds and vocabulary decisions 3.38 seconds.
All five segments fit one batch; this experiment does not implement continuous
refilling of finished lanes for larger recordings.
A bounded hardware capture uses five distinct 20-second excerpts from the same
public speech. All 862 expected graph calls have ANE predictions, with zero
target GPU intervals. Counts match the runtime timing log stage by stage.
This verifies the 4,096-slot path exercised by the full recording; the additional
8,192-slot five-lane entrypoint still needs an end-to-end transition check before
distribution. Long-context quality has not been qualified on iPhone.

Borrowing strided single-lane views from the full batch cache was numerically
correct but worse: 125.07 seconds, 8.78 GB peak and 28.29 seconds in prefill.
The selected path reuses contiguous prefill storage, then copies each complete
valid prefix into its decoder lane once. It preserves all context. Do not assume
a borrowed host view avoids backend packing or temporary storage.

| Mac M3 experimental profile | Full speech time | Peak client + ANE | Whisper-normalized WER |
| --- | ---: | ---: | ---: |
| 30 seconds, eight lanes | 39.37 s | 4.52 GB | 2.75% |
| Four minutes, one shared-block lane | 181.98 s | 2.89 GB | 2.43% |
| Four minutes, five shared-block lanes | 110.17 s | 5.42 GB | 2.43% |

The fast row is a three-run median; quality rows are one measured pass after
a complete warmup. All preserve the full 1,095.3-second recording. Preparation
and file I/O are excluded. The normalization caveat above applies: benchmark
normalization gives 4.46% for fast and 4.51% for both quality schedules. This
recording alone does not establish a general accuracy benefit.

The existing 30-second/eight-lane configuration remains the fast candidate;
long-context quality is experimental. No 1,000-second configuration is selected.

See [the workload roofline](ROOFLINE.md) for the explicit compute/bandwidth
assumptions, useful-position counts and distinction between encoder windows,
prefill blocks and independent decoder lanes.

## Memory audit

The host embedding table is mapped, not eagerly copied: a full-recording memory
map showed about 12 MB resident out of its 622 MB file. KV updates retained the
same backing addresses. Borrowed Core AI inputs did not reduce retention.
Core AI kept the previous batch's input buffers until the next call, so the
runtime now reuses cache storage between equal-shaped batches and initializes
new caches directly, without a temporary zero-filled array. Prefixes overwrite
valid history and masks exclude stale slots. Full-recording tokens are checked
against the previous implementation.
After buffer reuse and bounded benchmark audio loading, all four full-recording
passes had identical tokens to the prior runtime. Three warmed passes took
38.95–40.55 seconds (39.37-second median), with a 4.52 GB combined peak, including
the complete benchmark audio. This is a memory improvement; the small timing
difference does not establish a speed gain. After unload and one second for
backend teardown, ANE attribution returned to zero.

First-stage controls isolate another cost: prefill-only and decode-only assets
each load about 354 MB onto the ANE, while their combined asset loads about
708 MB. Source storage still shares approximately 353 MB. Eager compression of
one shared layer bank did not change the combined residency. This establishes
extra memory for the combined graphs, not the backend's internal packing format
or multiplier datatype. Four combined text assets account for about 2.83 GB;
the encoder/head assets add about 0.64 GB, and inference workspaces add 0.16 GB.
The eight-lane, 512-position host KV cache is 470 MB.

`--memory-audit` records allocation checkpoints; `--probe-asset` measures the
controls authored by `probe_asset_memory.py`. Measurements use simultaneous
public client/ANE task ledgers. Ordinary host footprint excludes substantial
ANE attribution on this Mac. Recording-wide phase switching is not used.
Batch sizes and segment lengths are explicit metadata; long-context work must
preserve the model's inference semantics.

For a single 20-minute input, the frontend produces about 15,600 audio tokens.
The FP16 KV cache costs `28 * 2 * 8 * 128 * 2 = 114,688` bytes per position:
1.79 GB for audio plus prompt, approximately 2.14–2.25 GB with 3,000–4,000 generated
tokens. W8 model data plus KV is about 4.2–4.3 GB before workspaces. Current Core
AI graph allocations raise the subtotal to about 5.6–5.7 GB before larger-input
workspaces. Full 16-head FP16 attention scores alone would be 7.80 GB per layer;
materialized probabilities could add another 7.80 GB. These matrices are avoidable
with tiled causal attention; full KV history is not. These are calculations,
not measurements or an implemented long-context entrypoint.

Qwen3-ASR has no native word timestamps. Clients can request a separate forced
alignment pass through `STTForcedAlignment`; ordinary transcription does
not run it automatically.

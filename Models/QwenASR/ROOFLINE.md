# Qwen3-ASR workload roofline

These are idealized bounds, not measured ANE bandwidth or occupancy. The working
compute reference is the provisional **18.6 FP16 TFLOP/s** discussed for M3.
The two bandwidth scenarios, **50 and 100 GB/s available to the ANE**, are
assumptions; the latter must not be interpreted as guaranteed ANE bandwidth.
W8A16 does not imply doubled arithmetic throughput.

Matrix counts come from the original checkpoint's safetensors headers at the
revision in `reference.py`:

| Component | Matrix parameters | Ideal W8 weight bytes |
| --- | ---: | ---: |
| Audio Transformer + projector | 305,135,616 | 305 MB |
| Text Transformer | 1,409,286,144 | 1.409 GB |
| Vocabulary head | 311,164,928 | 311 MB |

The frontend, normalization, quantization metadata, activations, intermediate
tensors, cache writeback and dispatch are excluded. Actual compiled traffic can
be greater. The embedding table is tied to the vocabulary head in the source;
the host's sparse embedding lookups are not another complete head read per step.

## Reuse threshold

For `P` dense matrix parameters reused across `S` positions, dominant arithmetic
is `2SP`. Ideal weight traffic is `P` bytes for W8 or `2P` bytes for FP16, so the
weight-only arithmetic intensity is approximately `2S` or `S` FLOPs/byte.
Parameter count cancels from this first-order crossover; it sets absolute
latency, not the required number of positions.

| Assumed bandwidth | W8 crossover | FP16 crossover |
| --- | ---: | ---: |
| 100 GB/s | 93 positions | 186 positions |
| 50 GB/s | 186 positions | 372 positions |

These are lower bounds on useful reuse, not optimal audio chunk lengths.
Additional traffic raises the required reuse, and increasing a padded shape
does not increase useful work.

## Audio encoder

The released offline configuration uses eight-second encoder windows; this is
Qwen's choice, not a context reduction introduced by our export. Qwen describes
training with dynamic windows from one to eight seconds in its
[technical report](https://arxiv.org/html/2601.21337v1#S2.SS1), and publishes
`n_window_infer: 800` in the
[checkpoint configuration](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/main/config.json).
The decoder receives the complete ordered audio-token prefix across these
windows. Our 30-second/four-minute ASR cuts determine where decoder context
resets; encoder windows do not reset it.

The native audio encoder attends within eight-second windows: 104 useful
positions at 13 positions/second. Our graph pads that window to 128 positions.
Extending an ASR segment from 30 seconds to four minutes increases the number of
encoder windows; it does not turn them into one global encoder attention window.

One complete useful window performs about **64.53 GFLOPs**, including dense
projections and attention, against an ideal 305 MB weight read. The resulting
ideal latency bound is **3.47 ms at 100 GB/s**, or **6.10 ms at 50 GB/s**.
For comparison, the weight-only crossover corresponds to about 7.2 seconds at
100 GB/s or 14.3 seconds at 50 GB/s. The latter exceeds the native attention
window; changing the utterance cut does not supply that extra reuse.

The measured five-lane four-minute recording pass contains 137 encoder windows:
136 with 104 valid positions and one with 95. Excluding padded positions gives
about 8.84 TFLOPs of encoder/projector work. Its encoder graph calls total
0.871 seconds: approximately **10.1 TFLOP/s**, or **55%** of the provisional
18.6-TFLOP/s reference. This is useful-work efficiency over graph-call wall time,
not hardware occupancy or end-to-end model utilization. The CNN frontend is
measured separately and is excluded from both this numerator and denominator.

## Text prefill and autoregressive decoding

For 28 layers, eight KV heads and 128 dimensions/head, FP16 past KV costs
`28 * 2 * 8 * 128 * 2 = 114,688` bytes per position per independent lane.
The following assumes each dense weight and past KV entry is read once.

| Workload | Arithmetic | Weight + past KV traffic | Intensity | Ideal time at 100 / 50 GB/s |
| --- | ---: | ---: | ---: | ---: |
| 64-position prefill, 4,096 past slots | 241.46 GFLOPs | 1.879 GB | 128.5 FLOPs/byte | 18.8 / 37.6 ms |
| Eight decoder lanes, 512 past slots each, including head | 28.47 GFLOPs | 2.190 GB | 13.0 FLOPs/byte | 21.9 / 43.8 ms |
| One decoder lane, 4,096 past slots, including head | 4.38 GFLOPs | 2.190 GB | 2.0 FLOPs/byte | 21.9 / 43.8 ms |
| Five decoder lanes, 4,096 past slots each, including head | 21.90 GFLOPs | 4.069 GB | 5.4 FLOPs/byte | 40.7 / 81.4 ms |

Attention arithmetic in every row counts all supplied cache slots; masked
positions make useful work lower. The prefill row also counts all 64 queries.
When the same block graph is used for
single-token decoding, only its first query is useful; the other 63 queries
must not be counted as improved useful ALU utilization. Sharing one graph may
still reduce resident weight duplication and preparation costs. Runtime and
energy consequences require separate measurements.

The eight-lane short-cache and single-lane long-cache rows have similar ideal
traffic per call, but the former can emit eight independent tokens. Five long
lanes improve weight reuse at the cost of five KV histories. The experimental
shared-layout decoder also projects 64 positions to retain prefill weight-bank
sharing: roughly 188.20 GFLOPs per five-token step including projection padding,
versus 21.90 GFLOPs for five queries at the full cache length. Projection padding
and masked attention work are not useful utilization.
Longer context does not parallelize autoregressive generation. These bounds
cannot select an optimal chunk policy without measured accuracy, runtime,
memory and preparation time.

## GPU comparison

Use the GPU's own effective compute and bandwidth ceilings in the same formula:
`S_crossover = P_GPU / (2 * B_GPU)` for ideal W8 dense weight reuse. A lower
compute ceiling lowers this crossover at equal bandwidth. Conversely, the
relevant bandwidth can differ between GPU and ANE even though both use unified
memory. The ANE's 18.6-TFLOP/s reference must not be used for GPU utilization.

Low-intensity autoregressive decode can remain bandwidth-bound on both devices;
prefill may become compute-bound much sooner on the GPU. Compiler lowering,
quantized-weight handling, cache layout and launch costs determine actual
latency. A GPU preference on an ANE-oriented graph is not a hardware roofline
measurement. No GPU compute ceiling or measured memory-bandwidth claim is made
in this report.

# MOSS-TTS-v1.5 for Glade

Published bundle: [coder543/moss-tts-v1.5-glade](https://huggingface.co/coder543/moss-tts-v1.5-glade).

Native Swift synthesis and authoring for
[`OpenMOSS-Team/MOSS-TTS-v1.5`](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5),
revision `cdd3b911b1585e3f2dbc7775ef10f9926f58850a` (Apache-2.0).
The optional `GladeMOSS` product exposes native Swift synthesis, budgeting
and batched language generation, with Python export/measurement controls.
See [the Swift interface](Swift.md). Mac qualification is recorded separately
from application integration and phone qualification.

The 8.49B model combines a Qwen3-8B causal backbone with 32 delayed audio
codebooks and a text/control stream. MOSS Audio Tokenizer, revision
`3cd226ba2947efa357ef453bcad111b6eafba782`, supplies about 0.89B decoder
parameters; its equally substantial encoder is unnecessary for generation
without reference audio. Native audio is 24 kHz at 12.5 code frames per second.

## Working designs

- GPU language control: affine 4-bit weights in 64-element groups, 8-bit audio
  heads, FP16 audio embeddings. Conversion reads one original tensor at a time
  instead of materializing the complete unquantized model on the 16 GB Mac.
- The original residual stream exceeds FP16 range. A scale of eight on that
  stream, corresponding output-projection scaling and adjusted normalization
  epsilon preserve the mathematical network. Gated MLP scale compensation
  further protects intermediate range. Quantized codes are unchanged by these
  power-of-two changes.
- GPU experiments fuse packed QKV and gate/up projections without requantizing.
  The audio heads share one projection and one batched sampling call. During
  audio generation, only two native text/control tokens are allowed, so their
  rows replace the full 155,648-row text projection. Native temperatures,
  top-k/top-p settings and delayed-codebook scheduling remain intact.
- Core AI waveform decoder: seventeen groups of four Transformer layers,
  using FP16 weights/activations and explicit persistent causal caches.
  Decoder chunks contain at most 64 code frames (5.12 seconds). All stages retain
  their original ten-second attention windows and absolute rotary positions.
  These chunks do not cut the language-model context.
- The small codec quantizer and stage-boundary projections use original FP32
  CPU weights. LFQ decoder lookup uses the learned codebook values directly;
  normalization belongs to encoder code selection.

The bounded GPU control is approximately 6.81 GB including decoder weights.
The codec has also been exported to public `.aimodel` assets. An ANE preference
alone is insufficient: the initial language decode layout ran entirely on GPU,
while the complete codec trace shows one ANE prediction and zero GPU intervals
for every captured group call.

## Reproduce

Run `reference.py` and `codec_fixture.py` in an isolated venv on a larger host
with the original downloaded checkpoints. `inspect_ranges.py` records the
unquantized model's activation extrema. Remote fixtures and workspaces are
disposable; retained evidence belongs outside that workspace.

```sh
python Models/MOSS/convert_mlx.py --checkpoint /path/to/moss-checkpoint \
  --codec /path/to/original-codec --output /path/to/gpu-control
python Models/MOSS/export_codec.py --checkpoint /path/to/original-codec \
  --fixture /path/to/original-codec-fixtures --output /path/to/coreai-codec
python Benchmarks/MOSS/mlx_control.py --model /path/to/gpu-control \
  --fixture /path/to/fixture --output /path/to/result \
  --activation rescaled-fp16 --optimized --codec-activation fp16
python Benchmarks/MOSS/hybrid.py --language-model /path/to/gpu-control \
  --codec /path/to/coreai-codec --prompt /path/to/original-prompt-ids.npy \
  --output /path/to/hybrid-result
```

The lower-level Python controls take native processor prompt IDs. The Swift
`moss-tts-bench` CLI and `MOSSSynthesizer` accept text directly and apply the
native text cleanup, prompt format and adaptive budgeting in Swift. Voice
conditioning has been checked against the original full-reference encoder;
application integration remains unqualified. See
[measured controls](../../Benchmarks/MOSS/README.md) for performance, numerical
limits and experimental placement results.

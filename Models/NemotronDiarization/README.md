# Nemotron 3 Diarization

This model is separate from the Nemotron streaming ASR family. The source is
[`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization)
at `f667ed73aee57d40cc39428eb768b4fd87a0a29e`, under OpenMDW-1.1.
The independent correctness oracle is Transformers source commit
`07338b6c74a578868368e6e549dea83414e4b8cb` (5.18.0.dev0), loaded in an isolated
Python path so existing ASR qualifications retain Transformers 5.16.0.

The two policies match the public configuration used by the app:

| Policy | New encoder frames | Right context | Speaker cache | FIFO | Cache update period |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast32, live | 32 | 4 | 264 | 40 | 40 |
| fast128, final | 128 | 4 | 264 | 40 | 40 |

All counts are 80 ms encoder frames. These imply 2.56 s / 10.24 s steps and
2.88 s / 10.56 s initial audio buffering. They are custom settings, not the
source processor's default `low_latency` policy. FluidAudio is a public-API
timing baseline, not a source for model or cache algorithms.

## Graph and host contract

The 31-layer, width-512 bidirectional Transformer uses full RoPE attention,
ordinary GELU feed-forward blocks, feature stacking, and a small convolutional
upsampling/classification head. The selected graphs use FP16 throughout. Each
bundle contains a feature-stacking projection (`embedding.aimodel`) and the
complete encoder/head (`encoder.aimodel`), plus frontend weights, the learned
silence embedding and `metadata.json`.

The host carries the source arrival-order speaker cache and FIFO; these are
input embeddings, not persistent per-layer K/V caches. Positions restart at each
invocation. The encoder capacities are 352 / 448 positions, including cache,
FIFO and lookahead; valid prefixes retain full attention. Zero the padded
projected encoder positions before the kernel-three upsampler. Masking only
attention keys does not preserve the convolution boundary.

`NemotronDiarizer` accepts arbitrary consecutive PCM blocks and bounds frontend
workspace internally. `finish()` scores remaining lookahead and partial feature
stacks. Updates carry an absolute `startFrame` in 10 ms units and time-major
probabilities for eight speaker slots. Slots follow source arrival order;
multiple speakers can be active on the same frame. Speaker-label smoothing,
segment merging and transcript assignment belong to the consumer.

```swift
let model = try NemotronDiarizationModelBundle(directory: bundleURL)
let diarizer = try NemotronDiarizer(bundle: model)
try await diarizer.prepare()
let updates = try await diarizer.process(pcm: samples)
let tail = try await diarizer.finish()
// Before a separate recording: try await diarizer.reset()
```

The CLI detects this bundle format and requires `--json`:

```sh
sttcoreai --model /path/to/fast32 --json --output speakers.jsonl audio.wav
```

## Validation and conversion

[Benchmark evidence](../../Benchmarks/NemotronDiarization/README.md) records
M3 throughput against FluidAudio, independent full-recording and multi-speaker
probability checks, and precision experiments. FP16 improves source agreement
with essentially the same throughput as W8A16. W8A16 fast32 introduced an extra
speaker slot on the multi-speaker sample and is not selected. Source agreement
is not a human-annotated diarization error rate (DER). iPhone qualification and
model publication remain separate work.

`export.py` checks the FP32 authoring graph against the independent model before
export, and records fixtures spanning cache growth and compression.
`validate_recording.py` runs the independent streaming oracle over complete
recordings. `compare_recording.py` compares raw per-frame probabilities.
`cache_fixture.py` generates model-free cache-selection fixtures; the native
implementation matches the source's CPU partial-selection behavior for tied
scores, including subsequent ordering.

Run conversion using the isolated Transformers source checkout in `PYTHONPATH`
and the environment with `coreai_torch`, selecting `--profile fast32` or
`--profile fast128`. FP16 is the default. `--fused-qkv` and `--query-tile 128`
are experiments, not selected defaults: neither improved the measured fast128
throughput. No private Apple APIs are used by the runtime.

## Experimental watchOS Core ML export

`export_coreml.py` converts the same encoder/head and feature-stacking graph to
portable `.mlpackage` files. It first checks the FP32 authoring graph against
the independent source on real streaming audio and records fixtures across
cache states. Conversion uses `skip_model_load=True`; it does not compile or
run Core ML. `--precision w8a16 --fp16-output /path/to/baseline` additionally
retains the FP16 baseline before compressing Transformer convolution weights
with Core ML's per-channel symmetric int8 compressor. The projection,
upsampler and classifier remain FP16. This quantizer requires its own
qualification; previous Core AI W8 quality results do not transfer to it.

The experimental metadata format is `nemotron3-diarization-coreml-v1`.
For fast32, `embedding` maps `stacked [1,1024,1,36]` to
`hidden [1,512,1,36]`; `encoder` takes `hidden [1,512,1,352]` and
`valid [1,1,1,352]`, and emits `logits [1,8,8,352]`. All graph input/output
arrays are FP16. fast128 changes the embedding capacity to 132 and encoder
capacity to 448. Frontend sidecars, silence embeddings, cache policy and
source arrival-order speaker slots match the Core AI contract.

`validate_coreml.py --bundle /path/to/bundle --compute-units cpu-only
--output agreement.json` explicitly loads and predicts the Core ML models,
reporting logits, probabilities and threshold disagreement against the source
fixtures. Run it in the shared machine's sequential model-measurement slot.
These fixed-cache comparisons do not measure recursive cache drift or DER.

The device benchmark's `CoreMLDiarizationBenchmark` uses public async Core ML
prediction and reuses the native frontend and cache updater. After separately
compiling `embedding.mlpackage` and `encoder.mlpackage` for watchOS, place their
`.mlmodelc` directories beside the metadata and sidecars. The harness accepts
this self-contained directory as `--model`; `--cpu-only` selects the CPU policy.
Predictions are serial because the stream's cache depends on each preceding
update. Initial compilation, cached load, inference and measured Watch memory
remain separate observations.

# Ming 3.0 TTS 0.5B on M3

Measured on the 16 GB M3 MacBook Air with macOS 27.0.1, using the complete
ordinary-text pipeline. Each configuration has three warm runs; model
preparation, warmup, output-file writing and Instruments are outside the
measurement. RTFx is generated audio duration divided by generation time.

The shared input is:

> Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.

| Language graph | Flow graph | Observed hardware | Median RTFx | Peak memory |
| --- | --- | --- | ---: | ---: |
| INT8 weights, FP32 normalization | Split INT8 projections | CPU + GPU + ANE | 0.891× | 1.15 GB |
| INT8 weights, bounded FP16 normalization | Split INT8 projections, GPU requested | CPU + GPU | 0.391× | 0.70 GB |
| FP16 weights, bounded FP16 normalization | Split INT8 projections | CPU + ANE | 1.699× | 2.00 GB |
| FP16 weights, bounded FP16 normalization | Unsplit INT8 projections | CPU + ANE | **1.892×** | **1.99 GB** |

Memory is the highest per-run sample of process physical footprint plus the
Neural Engine's no-footprint ledger, in decimal GB. It is not the size of the
download or a sum of overlapping GPU and unified-memory estimates.

The selected candidate generates 6.1 seconds of audio in 3.224 seconds on its
median run. Flow sampling accounts for 1.789 seconds, the language backbone
1.134 seconds, audio aggregation 0.150 seconds, and waveform decoding plus
inverse FFT 0.096 seconds. These stage measurements are nested within the
end-to-end timer.

The 0.5B label describes the language backbone. The complete synthesis path
contains 1,060,189,452 learned parameters; adding the reference encoder brings
the checkpoint to 1,479,451,276. The roughly 103-million-parameter flow network
runs ten times for every 80 ms of generated audio.

The improvement has a memory cost: FP16 language weights avoid the nonfinite
outputs observed with the bounded-normalization INT8 language graph on the
ANE. FP32 normalization was numerically correct but placed the language stage
on the GPU. The selected FP16 graph reaches the ANE. Removing flow projection
splits further improves throughput without changing the sampler schedule.
Each separate Instruments capture accounts for every expected graph call.
Hardware intervals establish execution, not utilization or exclusive placement
of every operator.

All four configurations recover the complete input text through Cohere
Transcribe. Repeated runs within a configuration produced identical waveforms,
so these are four distinct audio checks, not twelve independent quality samples.
This is an intelligibility check, not a perceptual-quality score.

The checkpoint revision is `e5bd8da31ecf1b9276cdbdda821fa891068f1368`.
All table timings use the same `ming-tts-bench` executable,
SHA256 `7e6db3c2d335368c1925bc04a510730e39449b02d9a13644b6b43229e104c2eb`.
Raw reports, waveforms, source fingerprints and placement captures are retained
in `glade-ming-tts-2026-10-20` on the scratch volume and linked to the AITracker
results. The selected candidate's three result IDs are
`0570d14f-61b7-4010-95e4-807e5072ea7a`,
`eb56f696-6281-4f34-8e3d-27e46cdb26bd`, and
`afea093b-93ed-4228-8ce5-24470ac98126`.

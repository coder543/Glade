# Bark Plus compiler-layout study

M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), October 24, 2026.
The first four encoder layers use the same pinned Bark Plus checkpoint,
768-position shape (717 valid positions), full relative attention, exp/division
SiLU and pre-GLU convolution mask. No attention context or learned values are
removed. This is a layer probe, not an end-to-end ASR throughput measurement.

| Storage / graph boundary | Source asset | Observed preparation | Warm graph call | Relative RMS error |
| --- | ---: | ---: | ---: | ---: |
| LUT4, four layers | 67.1 MB | 46.87 s | 46.47 ms | 0.1591% |
| LUT6, four layers | 91.3 MB | 17.78 s | 36.15 ms | 0.1591% |
| FP16, four layers | 210.7 MB | 13.13 s | 35.84 ms | 2.9274% |
| LUT4, two layers + two layers | 71.9 MB total | 45.41 s total | 54.22 ms total | 0.1267% / 0.1203% per stage |

Warm times are the mean of calls 2–4 after a separately retained first call.
The two-stage row sums independently measured stage times; it is not a measured
combined pipeline latency, and its errors describe each source-conditioned
stage rather than propagated end-to-end error. All inspected compiler plans
mark these probe functions fully on ANE; this table does not claim executed
hardware coverage or utilization.

LUT4 and LUT6 outputs are **bitwise identical** on this fixture. LUT6 stores the
same FP16 values in wider indices with eight source rows per palette group,
instead of two for LUT4. It reduced observed preparation by 62% and warm graph
time by 22%, at a 36% source-asset size increase. This identifies palette layout
as a useful compiler input, rather than simply minimizing graph or download size.
Splitting four layers into two did not meaningfully reduce their summed
preparation time. FP16's larger numerical error prevents adopting that control
without further correctness work.

Before each observation, only that asset's exact options entry was invalidated
through `STTModelCache.deleteEntry`. Underlying system compiler caches were not
purged, and assets were read from network storage. Preparation covers the
framework load/specialization call, not isolated compiler CPU time. Each layout
has one preparation observation; whole-model qualification and device checks
are required before changing a distribution. These findings do not establish
which layout is best for Cohere or Nemotron.

## Whole-model qualification

The complete LUT6 Plus bundle is 591.1 MB versus the 446.4 MB LUT4 control.
Three-run full-JFK medians improved from 5.127 to 3.937 seconds on M3 and from
4.025 to 2.347 seconds on iPhone Duo. Observed first preparation fell from
300.1 to 103.7 seconds on M3 and from 463.4 to 195.0 seconds on the phone.
These first observations are separate from the explicitly invalidated layer
probes above and do not establish guaranteed clean-system compilation times.

All 21 chunks retain source-token parity and 52/2,220 Whisper-normalized word
errors. The nearly-full-chunk encoder capture is bitwise identical to LUT4.
The separate M3 execution trace observes ANE activity in every encoder and
subsampling call and in batched decoding, with zero target GPU intervals.
Timing uses encoder concurrency two; attribution captures use one. The wider
lossless layout is now the Plus exporter default.

Raw reports, tensor identities, source identities and the durable preparation
journal are retained in AITracker's **Bark Plus compiler-layout study** dataset
(`7b82a3ad-5df6-4a4f-8efb-edd488005dd8`), outside the shared audio-input list.

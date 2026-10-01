# iPhone specialization cache comparison

September 28, 2026; iPhone 15 Pro Max; Release GraniteBenchmark, signed for
`group.zeropascals.Models`. Public `AIModel.specialize`, ANE-preferred options,
default cache policy. Each row starts a fresh process. Source package hashes
match between cache modes. Preparation includes loading every exported function;
these timings are not inference or ANE-placement measurements.

| Source graph | Cache | Result | Seconds |
| --- | --- | --- | ---: |
| Cohere subsampling | App Group | failedToSpecialize | 4.06 |
| Same installed source | App-private | Success | 4.20 |
| Same installed source, repeat | App Group | failedToSpecialize | 0.11 |
| Identical bytes copied to a fresh private source path | App Group | failedToSpecialize | 4.15 |
| Cohere encoder 0 | App Group | failedToSpecialize | 36.60 |
| Same installed source | App-private | Success | 39.45 |
| Parakeet V2 Fast subsampling | App Group | Success | 0.07 |
| Parakeet V2 Fast encoder | App Group | Success | 0.70 |

Every row remained in the foreground. Failures were
`CoreAIDelegates.AIModelError.failedToSpecialize` (NSError code 1), not
`AssetError`; NSError userInfo was empty. There was no debugMessage or underlying
cause available from the thrown errors. No cache entries or downloaded model
files were deleted by these paired probes.

This demonstrates a cache-dependent failure for two Cohere graphs. It does not
explain the compiler's internal cause or reproduce the reported VoiceTyper
Parakeet failure. A fresh source path did not avoid the Cohere failure. Shipping
apps disable shared specializations and retain shared downloaded weights.

## Complete private-cache check

The harness verified all 32 bundle files against the publisher's SHA256 manifest,
then prepared the complete seven-asset Cohere runtime. Preparation took 68.43 s;
this reused some previously compiled assets and included one automatic private
subsampling-cache repair after a function-load error. It is not a cold compilation
measurement. The 20-second excerpt of JFK's “We choose to go to the Moon” speech
transcribed in 0.507 s after warmup. A fresh-process repeat prepared in 0.323 s
and transcribed in 0.500 s, with identical token IDs and text. Both remained in the
foreground. No Instruments placement claim is made for these cache checks.

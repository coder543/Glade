# Core AI ahead-of-time compilation experiments

September 26, 2026, M3 MacBook Air, macOS 27 build 26A428.
Public `coreai-build` version `3600.83.1`, architecture `h15g`, platform `macOS`,
deployment target `27.0`, preferred compute `neural-engine`. Shipping code uses
public Core AI APIs only. OS cache manifests and process samples below are
diagnostic evidence, not runtime dependencies.

## Distinguish three outcomes

1. A compiler can return zero while logging failed offline ANE compilation.
   Such an artifact can contain GPU fallback code. It is not evidence of a
   partially finished ANE program that will become fully ANE on the client.
2. Successful offline ANE compilation produces an ANE region and appropriate
   placement metadata. It still needs native numerical and placement checks.
3. Even a successfully compiled ANE region can require more device-side
   preparation on first load. Do not equate a `.aimodelc` extension with zero
   first-use compilation or a warm cache.

The full Parakeet split-GLU first-load sample explicitly passes through
`ANEHelper::getFromPreCompiled`, then waits in the ANE client's compilation
request. Apple's large-model compiler service is active. This observation
does not require invoking those private symbols; it came from the standard
macOS `sample` tool attached to our own process.

## Parakeet: avoid the GLU slice failure

The original 192-position Fourier encoder exits the offline compiler with
errors such as bounds `1024 >= 256/768`, taking 81.24 seconds and producing
1,808,820,504 bytes of fallback output. It has no offline ANE region.

A controlled four-block comparison isolates the GLU representation:

| Four-block graph | Offline seconds | Compiled bytes | ANE result |
| --- | ---: | ---: | --- |
| Original wide projection then split | 12.11 | 301,348,732 | Failed |
| Separate value and gate projections | 3.01 | 105,647,484 | Passed |

The second graph keeps the same weights and per-output-row quantization groups.
Rewritten FP32 relative RMS is `5.97854e-7`. Native source and AoT versions both
have `0.0152067` relative RMS versus the independent FP32 oracle, and run in
4.331 and 4.303 ms respectively in the same validated sustained harness.
This is a representation workaround, not a reduction in layers or context.

The complete 24-block split-GLU encoder also compiles without diagnostics:
25.54 seconds, 627,551,434 source bytes and 633,184,707 compiled bytes. Its
offline metadata identifies the whole function as ANE with no GPU activity.
The native complete-model source and AoT bundles produce identical tokens over
all 74 JFK chunks and all five measured runs. Warm medians are 1.930 seconds
(source) and 1.892 seconds (AoT), with normal thermals. This small difference
does not establish a material speedup.

First-use AoT preparation takes **584.21 seconds**, of which 583.79 seconds is
the encoder. The subsequent source preparation takes 6.83 seconds but can reuse
underlying device preparation, so it is **not a matched cold-load comparison**.
A two-second diagnostic process sample was taken during the long first load;
the ordinary warm inference measurements were not instrumented.

The split-GLU source variant itself differs from the existing winner in 30
chunks (including punctuation), with 82 rather than 79 Whisper-normalized word
errors out of 2,220. Primary normalization gives 103 rather than 94 errors out
of 2,219. This is a small but real native rounding/accuracy change; compiler
success does not justify silently promoting it over the existing artifact.
The AoT and source versions of the variant have exactly the same differences.
The original fast bundle remains the default benchmark recommendation.

A warmed full-recording AoT trace contains 241 ANE predictions and zero
target-process GPU intervals. All 74 subsampling calls, 74 encoder calls and
the batched decoder interval contain ANE activity. The scalar warmup is outside
the trace. Cached AoT preparation is 0.400 seconds on this second process load.

Other original Parakeet components compile as follows:

| Component | Offline seconds | Compiled bytes | Placement metadata |
| --- | ---: | ---: | --- |
| Subsampling | 0.244 | 4,407,889 | ANE |
| Batched FP16 decoder, 16/32/64/128 lanes | 0.404 | 12,283,921 | ANE |
| Scalar FP32 decoder | 0.244 | 50,585,660 | Non-ANE, as expected for this graph |

The measured fast configuration uses the batched decoder. Its separate scalar
warmup must not be presented as an all-ANE path.

## Granite 5 initial attempt

The original best six-shape Fourier stage emits repeated slice/bounds failures,
including `2048 >= 512`. The owned offline compiler was interrupted after
700.23 seconds without a completed artifact. This is a failed attempt, not an
AoT size result. Maximum compiler RSS was 9,149,382,656 bytes; process footprint
was substantially smaller. Full diagnostics were retained in compressed form.

Separate GLU projections and separately projected 2,048-entry vocabulary
partitions avoid the analogous failure in a 512-frame full-network control.
FP32 authoring retains every final argmax, and offline compilation succeeds in
14.96 seconds with 529,507,292 output bytes and no diagnostics. Complete shared-
shape compilation also succeeds: 72.05 seconds, 532,023,849 source bytes and
563,651,400 compiled bytes. All six static functions have offline ANE regions
and fully-ANE/no-GPU metadata.

The complete JFK recording passes native validation: every token matches both
the source variant and the existing best Fourier bundle in all five runs.
AoT median is **2.263 seconds** versus **2.249 seconds** for the source variant,
with normal thermals. There is no material warm-performance difference.

First-use AoT preparation is **654.28 seconds**. Source preparation afterwards
is 30.33 seconds, again with a potentially warm underlying ANE cache, not a
matched cold control. This successful artifact therefore does not solve the
initial compilation delay in the current SDK.

A separate warmed full-recording trace confirms 21 ANE predictions, all 21
stage calls containing ANE activity, and zero target-process GPU intervals.
Cached AoT preparation is 0.041 seconds. A paired source/AoT short-audio check
also executes each of the six static capacities (512 through 3,072) and retains
identical tokens at every capacity.

The original shared CTC projection is tied to the intermediate CTC head in the
checkpoint. Partitioning the final projection adds source storage for those
partition constants; it does not add learned parameters. The existing release
bundle remains unchanged while this export is retained as an AoT experiment.

## Reproduction and interpretation

`Benchmarks/compile_aot.py` runs public compilation sequentially and records
source hashes, file inventories, compiler logs, return codes, placement claims
and offline region files. It does not label a graph validated from exit status.

Swift accepts canonical `encoder.aimodelc`, `subsampling.aimodelc`,
`decoder.aimodelc`, `decoder_batch.aimodelc` and TurboCTC `stage_N.aimodelc`
assets in separate experimental bundles. A compiled asset takes precedence if
both forms exist, and Core AI validates compatibility. A broken compiled asset
does not silently fall back to a source file. These M3 artifacts are not a
universal macOS/iOS distribution or an iPhone validation.

Failed and superseded single-shape probe directories were removed after
recording their inventories and fixtures. The complete candidate bundles and
diagnostics were retained. No user audio or unrelated OS caches were removed.

Machine-readable records: [`aot-2026-09-26.json`](aot-2026-09-26.json) and
[`Parakeet/long-context-2026-09-26.json`](Parakeet/long-context-2026-09-26.json).
Portable source/compiled bundles, complete native reports, compiler logs and
traces are archived under
`/Volumes/aiscratch/lexeme-granite-coreai/long-context-aot-2026-09-26`.

## Distribution decision

The user elected to drop compiled assets on September 26. Neither model has
shown a significant first-load benefit: first-use preparation still took
584 seconds for Parakeet and 654 seconds for Granite 5. Warm inference was
essentially unchanged. Releases therefore contain source `.aimodel` assets
only. Generated `.aimodelc` directories were removed from the local candidates
and the experiment archive; source assets, compiler reports, inventories and
numerical/timing evidence remain for reproducibility. The archived checksum
inventory describes the original archive and includes the removed files.

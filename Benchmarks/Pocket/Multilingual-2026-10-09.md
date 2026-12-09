# Pocket multilingual qualification

October 9, 2026. Standard six-layer source models and official conditioning,
matched by language. Optional profiles total 116–121 MB each (823 MB together).
English provides Alba and Anna; the other six languages each have an official
preset. No source weights or audio are committed.

Three warmed Release common-session passes per sample, seed 42 and resident
execution. Preparation, warmup and WAV writing are excluded. Generated audio,
not input text length or original speech duration, determines RTFx.

| Language · preset | M3 RTFx | iPhone 15 Pro Max RTFx | Phone peak |
| --- | ---: | ---: | ---: |
| en · Alba | 23.8× | 12.8× | 286 MiB |
| en · Anna | 22.9× | 13.0× | 268 MiB |
| fr · Estelle | 22.4× | 11.1× | 270 MiB |
| de · Juergen | 25.3× | 13.5× | 284 MiB |
| pt · Rafael | 24.6× | 12.2× | 269 MiB |
| it · Giovanni | 23.8× | 13.8× | 273 MiB |
| es · Lola | 23.1× | 11.6× | 276 MiB |
| nl · Daan | 23.3× | 12.8× | 276 MiB |

The complete 2,201-word “We choose to go to the Moon” transcript is one input
request with 90 native chunks. Mac: 641.68 seconds of output in 30.31 seconds,
21.2×. Phone: 642.16 seconds in a 40.71-second median, 15.8×; 409 MiB sampled
client peak including output PCM. All phone repetitions match PCM hashes and
remain nominal thermally. Full audio and traces are retained in private scratch storage.

Initial observed phone preparation is 10.2–11.1 seconds/profile; no public or
underlying compiler cache was invalidated. Cached English/Anna uses the same
graphs and prepares in 0.079 seconds. Seven independent phone launches confirm
ANE predictions for all observed language/codec calls and no target GPU intervals.
Codec 2/4/8 is traced per profile; batch 1 is functionally exercised 49 times per
full English pass, without a new placement trace for that entrypoint.

70 original text processing references pass. Every FP32 export control is below
3e-6 relative RMS. Eight post-quantization 64-frame controls measure 1.7–2.4%
aggregate teacher-forced latent RMS; they do not imply free-running equivalence.
Cohere recognizes the short clips coherently. French clairière/carrière and
Dutch spelling differences remain sample limitations, not a measured WER result.

[Machine-readable results](multilingual-2026-10-09.json) include exact source
revisions, numerical controls, stage placement and separate preparation data.

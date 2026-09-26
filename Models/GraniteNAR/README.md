# Granite Speech 4.1 2B NAR authoring

Model implementation, reference execution, conversion and packaging live here,
alongside `Models/GraniteTurboCTC` and `Models/Parakeet`. Swift inference remains
in `Sources/STTCoreAI`; measurement drivers, traces analysis and results remain
in [`Benchmarks/Granite`](../../Benchmarks/Granite/README.md).

The pinned source is `ibm-granite/granite-speech-4.1-2b-nar`, revision
`a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2`, Apache-2.0. Generated weights belong
outside this repository.

The [public model card](https://huggingface.co/coder543/granite-speech-4.1-2b-nar-coreai)
reports M3 measurements for JFK's “We choose to go to the Moon” speech:
**0.408 s** for the 20-second excerpt and **21.90 s** for the 18-minute
15-second recording. Observed full-bundle preparation took **24 min 2 s**,
including missing-cache recovery; the next cached preparation took **0.775 s**.
Preparation and transcription are separate measurements, with detailed scope
and cache history in the model card and [results](../../Benchmarks/Granite/RESULTS.md).

- `ane.py`, `tiled.py`: channels-first model components and numerical stabilization.
- `common.py`, `reference.py`, `calibration.py`: pinned source loading and fixtures.
- `export_tiled.py`, `export_fused_editor.py`: initial bounded components and fused editor.
- `export_enumerated_editor.py`, `export_wide_projector.py`,
  `export_whole_encoder.py`, `export_enumerated_encoder.py`: the optimized shared-shape path.
- `export_utils.py`: shared public Core AI conversion helper.
- Other `export_*` files: retained diagnostic graph variants.
- `package.py`: materialize a validated scratch bundle as regular files for distribution.
- `test_math.py`: model-free mathematical checks.

Run scripts directly, for example `python Models/GraniteNAR/package.py --help`.
Full export commands and measured limitations are in the
[benchmark guide](../../Benchmarks/Granite/README.md). The move from
`Benchmarks/Granite` changes source organization, not asset hashes, the bundle
format, runtime dispatch or existing installed models.

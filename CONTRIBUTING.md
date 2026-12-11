# Contributing

Glade is a Swift package family with four packages in one repository:
the root `Glade` library, `GladeTools`, `GladeCLI`, and the `GladeDemo`
app (its own Xcode project plus a small test package).

## Prerequisites

- Xcode 27 on an Apple silicon Mac running macOS 27. The package builds
  for iOS Simulator, but Core AI inference requires a physical iPhone
  or Mac; routine tests are model-free and never download weights.
- Python 3 only for the export/benchmark tooling under `Models/` and
  `Benchmarks/`; each model directory documents its own environment.

Glade's own code is licensed under the Apache License, Version 2.0 (see
[`LICENSE`](LICENSE)). Model bundles carry their own licenses (see each model
card), and native alignment notices live in `Notices/`. Don't redistribute a
bundle without reviewing both.

## Tests

Run everything model-free, sequentially, from the repository root:

```sh
Scripts/test.sh
```

That runs the four Swift suites (root, GladeTools, GladeCLI, GladeDemo
tests) plus the format checker. Keep builds and test sessions
sequential: concurrent SwiftPM/Xcode builds corrupt each other's
derived data. Real-model benchmarks are explicit `glade` CLI or
`Benchmarks/Device` harness invocations; keep weights, recordings,
compiled caches, and raw Instruments traces out of Git.

## Formatting

Format edited Swift with `swift format` (default rules are canonical)
and verify with `python3 Scripts/check-swift-format.py`. Some older
files predate the checker; only reformat files you touch.

## Reporting results

Perf reports name hardware models and OS builds, never personal device
names, hostnames, UDIDs, or absolute local paths. Benchmark evidence
under `Benchmarks/` keeps numbers and hashes but strips machine paths
to basenames or repo-relative paths.

## Signing

No development team is tracked in the demo or device-benchmark
projects. For your own build, select your team in Xcode (stored
per-user, not tracked) or pass `DEVELOPMENT_TEAM=…` to `xcodebuild`.

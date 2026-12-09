#!/bin/bash
# Runs every model-free test suite in this repo, sequentially.
# Real-model benchmarks stay explicit CLI/harness invocations; nothing
# here downloads weights or starts inference. See CONTRIBUTING.md.
set -euo pipefail
cd "$(dirname "$0")/.."

swift test -c release --no-parallel --jobs 4
swift test --package-path GladeTools -c release --no-parallel --jobs 4
swift test --package-path GladeCLI -c release --no-parallel --jobs 4
swift test --package-path GladeDemo --no-parallel --jobs 4
python3 Scripts/check-swift-format.py

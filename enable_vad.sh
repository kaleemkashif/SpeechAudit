#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
test -x .venv/bin/python || python3 -m venv .venv
.venv/bin/python -m pip install 'onnxruntime>=1.18'
# Only the bundled ONNX weights are used. The PyTorch wrapper is never imported.
.venv/bin/python -m pip install --no-deps 'silero-vad==6.3'

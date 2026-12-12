#!/usr/bin/env bash
# Run with the intended Python 3.12 virtual environment activated on a CUDA node.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Expected Python 3.12")'
command -v nvcc >/dev/null || { echo 'Load the CUDA 12.4 Toolkit so nvcc is on PATH.' >&2; exit 1; }
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools==80.9.0 wheel ninja -r "$root/experiments/icons/requirements.txt"
python -m pip install --no-build-isolation fast-jl==0.1.3
python - <<'PY'
import fast_jl
import torch
from trak.projectors import CudaProjector
from transformers import Qwen3VLForConditionalGeneration
print('Selection environment ready. Visible GPUs:', torch.cuda.device_count())
PY

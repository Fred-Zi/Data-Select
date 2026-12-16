#!/usr/bin/env bash
# Run from the repository root. Paths are relative to your current directory.
set -euo pipefail
method=$(python -c 'import json; print(json.load(open("assets/metadata.json"))["method"])')
data="work/$method"
out="runs/$method"
prepare=()
train=()
plan=false
model=
while (( $# )); do
    case "$1" in
        --data-dir) data=${2:?missing data directory}; shift 2 ;;
        --output-dir) out=${2:?missing output directory}; shift 2 ;;
        --raw-dir|--cache-dir) prepare+=("$1" "${2:?missing path}"); shift 2 ;;
        --local-only) prepare+=("$1"); shift ;;
        --model-dir) model=${2:?missing local model directory}; shift 2 ;;
        --plan) plan=true; shift ;;
        --resume|--cpu) train+=("$1"); shift ;;
        --num-gpus|--batch-size|--grad-accum|--dynamic-batch|--lr|--seed|--save-steps|--stop-after)
            train+=("$1" "${2:?missing value}"); shift 2 ;;
        -h|--help)
            echo "bash run.sh --model-dir MODEL [--raw-dir RAW] [--cache-dir CACHE] [--local-only] [train options]"
            exec python scripts/train.py --help ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if "$plan"; then
    exec python scripts/train.py --plan "${train[@]}"
fi
[[ -d "$model" ]] || { echo "Pass --model-dir pointing to local Qwen3-VL weights" >&2; exit 2; }
python scripts/train.py --plan "${train[@]}"
python -u scripts/prepare_subset.py --output-dir "$data" "${prepare[@]}"
exec python -u scripts/train.py --data-dir "$data" --model-dir "$model" --output-dir "$out" "${train[@]}"

#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage:
  train_sft.sh [--labels FILE.tsv.gz] --prepared-dir DIR --output-dir DIR [options]
  train_sft.sh --dataset DATA/train.jsonl --output-dir DIR [options]

Without --labels, --prepared-dir uses this branch's configs/default-selection.txt.
Preparation: --cache-dir DIR, --local-only, --limit N (first N labels)
Training:    --model-dir DIR, --epochs 1, --learning-rate LR, --batch-size N,
             --grad-accum N, --max-length N, --max-steps N
             --init-adapter DIR starts with its trainable LoRA weights.
             --resume-from-checkpoint DIR resumes a checkpoint in this --output-dir.
             --prism-epoch uses the prepared PRISM epoch order and historic LR schedule.
             --cpu runs a CPU smoke test (use a small local test model).
             --print-command prints commands without preparing data or training.
--local-only uses cached source shards and an explicit local --model-dir.
Each SFT stage runs one epoch. --max-steps may shorten that epoch for a smoke test.
Use a new --output-dir for each run. Use --dataset to reuse prepared training data.
CUDA_VISIBLE_DEVICES and NPROC_PER_NODE control the GPU(s) and DDP process count.
HELP
}
die() { echo "train_sft: $*" >&2; exit 2; }
labels='' prepared='' dataset='' output='' cache='' model_dir=''
limit='' steps='' epochs=1 lr=1e-4 batch=1 accum=16 length=32768
local_only=false print_only=false cpu=false prism_epoch=false
init_adapter='' resume=''
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --local-only) local_only=true; shift; continue ;;
        --prism-epoch) prism_epoch=true; shift; continue ;;
        --cpu) cpu=true; shift; continue ;;
        --print-command) print_only=true; shift; continue ;;
    esac
    (($# >= 2)) && [[ -n $2 && $2 != --* ]] || die "missing value for $1"
    case "$1" in
        --init-adapter) init_adapter=$2 ;; --resume-from-checkpoint) resume=$2 ;;
        --labels) labels=$2 ;; --prepared-dir) prepared=$2 ;;
        --dataset) dataset=$2 ;; --output-dir) output=$2 ;;
        --cache-dir) cache=$2 ;; --model-dir) model_dir=$2 ;;
        --limit) limit=$2 ;; --max-steps) steps=$2 ;;
        --epochs) epochs=$2 ;; --learning-rate) lr=$2 ;;
        --batch-size) batch=$2 ;; --grad-accum) accum=$2 ;; --max-length) length=$2 ;;
        *) die "unknown option: $1" ;;
    esac
    shift 2
done

[[ $epochs =~ ^0*1([.]0+)?$ ]] || die "each SFT stage uses exactly one epoch; use --epochs 1"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z $labels && -z $dataset && -n $prepared ]]; then
    branch_default="$script_dir/../configs/default-selection.txt"
    [[ -s $branch_default ]] || die "this branch has no published default selection; specify --labels or --dataset"
    mapfile -t defaults < "$branch_default"
    [[ ${#defaults[@]} == 1 && -n ${defaults[0]} && ${defaults[0]} != /* ]] || die "invalid branch default in $branch_default"
    labels="$script_dir/../${defaults[0]}"
fi
[[ -n $output ]] || die "specify --output-dir"
[[ -n $labels && -z $dataset || -z $labels && -n $dataset ]] || die "choose one of --labels and --dataset"
for value in "$length" "$batch" "$accum" "${limit:-1}" "${steps:-1}"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || die "limits, sizes and step counts must be positive integers"
done
output=$(realpath -m -- "$output")
if [[ -n $resume ]]; then
    [[ -z $init_adapter && -n $dataset ]] || die "resume requires --dataset and is exclusive with --init-adapter"
    resume=$(realpath -- "$resume")
    [[ -f $resume/trainer_state.json && $(dirname -- "$resume") == "$output" ]] || die "expected checkpoint inside --output-dir"
else
    [[ ! -e $output ]] || die "output already exists: $output (choose a new run directory)"
fi
if [[ -n $init_adapter ]]; then
    init_adapter=$(realpath -- "$init_adapter")
    [[ -f $init_adapter/adapter_model.safetensors && -f $init_adapter/adapter_config.json ]] || die "incomplete --init-adapter"
fi
if [[ $prism_epoch == true && ( -n $steps || -z $dataset ) ]]; then
    die "--prism-epoch requires --epochs 1, an ordered --dataset, and epoch-based stopping"
fi
if [[ -n $model_dir ]]; then
    [[ -d $model_dir ]] || die "missing model directory: $model_dir"
    model_args=(--model "$(realpath -- "$model_dir")")
else
    [[ $local_only == false ]] || die "--local-only requires --model-dir"
    model_args=(--model Qwen/Qwen3-VL-8B-Instruct --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)
fi
python_bin=$(type -P python) || die "activate the Python training environment"
python_bin=$(realpath -s -- "$python_bin")
if [[ -n $labels ]]; then
    [[ -f $labels && -n $prepared ]] || die "--labels needs an existing label file and --prepared-dir"
    prepared=$(realpath -m -- "$prepared")
    [[ $prepared != "$output" && $prepared != "$output/"* && $output != "$prepared/"* ]] || die "prepared data and training output require separate directories"
    prepare=("$python_bin" "$script_dir/prepare_subset.py" --labels "$(realpath -- "$labels")" --output-dir "$prepared")
    [[ -z $cache ]] || prepare+=(--cache-dir "$(realpath -m -- "$cache")")
    [[ -z $limit ]] || prepare+=(--limit "$limit")
    if [[ $local_only == true ]]; then prepare+=(--local-only); fi
    dataset=$prepared/train.jsonl
    if [[ $print_only == true ]]; then
        printf '%q ' "${prepare[@]}"; printf '\n'
    else
        "${prepare[@]}"
    fi
else
    [[ -z $prepared && -z $cache && -z $limit ]] || die "--prepared-dir, --cache-dir and --limit apply to --labels"
    [[ -s $dataset ]] || die "empty or missing dataset: $dataset"
    dataset=$(realpath -- "$dataset")
fi

export IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=1024
if [[ $local_only == true ]]; then export HF_HUB_OFFLINE=1; fi
weight_decay=0.1 beta2=0.95
if [[ $prism_epoch == true ]]; then weight_decay=0.01; beta2=0.999; fi
train=("$python_bin" -m swift.cli.main sft
    "${model_args[@]}" --model_type qwen3_vl --use_hf true --check_model false
    --dataset "$dataset" --split_dataset_ratio 0
    --strict true --lazy_tokenize true --truncation_strategy delete --loss_scale last_round
    --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05
    --target_modules all-linear --freeze_vit true --freeze_aligner true
    --torch_dtype bfloat16 --bf16 true --attn_impl sdpa --gradient_checkpointing true
    --per_device_train_batch_size "$batch" --gradient_accumulation_steps "$accum"
    --num_train_epochs 1 --learning_rate "$lr" --max_length "$length"
    --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay "$weight_decay"
    --optim adamw_torch_fused --adam_beta1 0.9 --adam_beta2 "$beta2" --max_grad_norm 1
    --save_strategy steps --save_steps 500 --save_total_limit 2
    --eval_strategy no --report_to none --logging_steps 10 --seed 42 --data_seed 42
    --dataloader_num_workers 0 --output_dir "$output" --add_version false)
if [[ $prism_epoch == true ]]; then
    train+=(--external_plugins "$script_dir/prism_epoch_optimizer.py" --optimizer prism_epoch_adamw
            --dataset_shuffle false --train_dataloader_shuffle false)
fi
[[ -z $init_adapter ]] || train+=(--adapters "$init_adapter")
[[ -z $resume ]] || train+=(--resume_from_checkpoint "$resume")
if [[ $cpu == true ]]; then export CUDA_VISIBLE_DEVICES=""; train+=(--use_cpu true); fi
if [[ -n $steps ]]; then
    train+=(--max_steps "$steps" --external_plugins "$script_dir/one_epoch_guard.py" --callbacks one_epoch_guard)
fi
if [[ $print_only == true ]]; then
    printf 'cd %q && ' "$(dirname -- "$dataset")"
    if [[ $cpu == true ]]; then printf "CUDA_VISIBLE_DEVICES='' "; fi
    printf 'IMAGE_MIN_TOKEN_NUM=64 IMAGE_MAX_TOKEN_NUM=1024 '
    if [[ $local_only == true ]]; then printf 'HF_HUB_OFFLINE=1 '; fi
    printf '%q ' "${train[@]}"; printf '\n'
    exit 0
fi
mkdir -p -- "$(dirname -- "$output")"
if [[ -z $resume ]]; then mkdir -- "$output" || die "another run already owns $output"; fi
# Relative image paths in an externally prepared JSONL resolve beside that file.
cd -- "$(dirname -- "$dataset")"
exec "${train[@]}"

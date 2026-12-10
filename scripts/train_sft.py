#!/usr/bin/env python3
"""Train one epoch of LoRA SFT on an already prepared dataset."""
import argparse
import json
import os
import shlex
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
DEFAULT_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def add_batch_options(parser):
    parser.add_argument('--batch-size', type=positive, help='Logical samples per device (default: 1, or 8 in dynamic mode)')
    parser.add_argument('--dynamic-batch', nargs='?', const=8192, type=positive, metavar='TOKENS',
                        help='Split each logical batch by padded token count. Default budget 8192; long singletons run alone.')


def read_config(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def model_reference(value, local_only):
    path = Path(value).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if local_only or value.startswith(('.', '/', '~')) or value.count('/') > 1 or path.exists():
        raise ValueError(f'model directory does not exist: {value}')
    return value  # Hugging Face model ID


def adapter_base(checkpoint, local_only):
    config = read_config(checkpoint / 'adapter_config.json')
    saved = read_config(checkpoint / 'args.json')
    base = config.get('base_model_name_or_path')
    revision = config.get('revision')
    if not revision and saved.get('model') == base:
        revision = saved.get('model_revision')
    for value, revision in [(base, revision),
                            (saved.get('model'), saved.get('model_revision'))]:
        if value:
            try:
                return model_reference(value, local_only), revision
            except ValueError:
                continue
    raise ValueError(f'{checkpoint}: cannot locate its base model. Supply --model BASE --init-adapter {shlex.quote(str(checkpoint))}')


def model_options(args):
    resume = args.resume_from_checkpoint
    model = args.model or args.model_dir or (str(resume) if resume else DEFAULT_MODEL)
    model = model_reference(model, args.local_only or bool(args.model_dir))
    revision = None
    adapter = args.init_adapter
    checkpoint = Path(model)
    if checkpoint.is_dir() and (checkpoint / 'adapter_config.json').is_file():
        if adapter:
            raise ValueError('choose a single adapter checkpoint for the starting weights')
        model, revision = adapter_base(checkpoint, args.local_only)
        if not resume:
            adapter = checkpoint

    options = ['--model', model]
    if not revision and model == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    if revision:
        options += ['--model_revision', revision]
    model_type = args.model_type
    if Path(model).is_dir():
        config_path = Path(model) / 'config.json'
        if not config_path.is_file():
            raise ValueError(f'{model}: expected config.json in the base model or full checkpoint directory')
        # Swift also registers embedding and reranking models for these architectures.
        config_type = read_config(config_path).get('model_type')
        if not model_type and config_type in ('qwen3_vl', 'qwen3_vl_moe'):
            model_type = config_type
    if model_type:
        options += ['--model_type', model_type]
    if args.template:
        options += ['--template', args.template]
    if adapter:
        adapter = adapter.expanduser().resolve()
        weights = ['adapter_model.safetensors', 'adapter_model.bin']
        if not (adapter / 'adapter_config.json').is_file() or not any((adapter / w).is_file() for w in weights):
            raise ValueError(f'incomplete LoRA checkpoint: {adapter}')
        options += ['--adapters', str(adapter)]
    return options


def train(args):
    dataset = args.data_dir / 'train.jsonl' if args.data_dir else args.dataset
    dataset = dataset.expanduser().resolve()
    if not dataset.is_file() or not dataset.stat().st_size:
        raise ValueError(f'missing or empty prepared dataset: {dataset}')
    if args.epochs != 1:
        raise ValueError('each SFT run trains for one epoch')
    if args.prism_epoch and args.max_steps:
        raise ValueError('--prism-epoch uses epoch-based stopping and cannot take --max-steps')
    resume = args.resume_from_checkpoint
    if resume:
        resume = args.resume_from_checkpoint = resume.expanduser().resolve()
        if not (resume / 'trainer_state.json').is_file():
            raise ValueError(f'missing trainer_state.json in {resume}')
        if args.init_adapter:
            raise ValueError('choose --init-adapter for new training or --resume-from-checkpoint for an interrupted run')
    output = args.output_dir
    if output is None:
        output = resume.parent if resume else Path('runs') / f'sft-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}'
    output = output.expanduser().resolve()
    if resume and resume.parent != output:
        raise ValueError('--resume-from-checkpoint must belong to --output-dir')
    if not resume and output.exists():
        raise ValueError(f'output directory already exists: {output}. Choose a fresh --output-dir.')

    cmd = [sys.executable, '-m', 'swift.cli.main', 'sft', *model_options(args),
           '--use_hf', 'true', '--check_model', 'false', '--load_args', 'false',
           '--dataset', str(dataset), '--split_dataset_ratio', '0',
           '--strict', 'true', '--lazy_tokenize', 'true', '--truncation_strategy', 'delete', '--loss_scale', 'last_round',
           '--tuner_type', 'lora', '--lora_rank', '16', '--lora_alpha', '32', '--lora_dropout', '0.05',
           '--target_modules', 'all-linear', '--freeze_vit', 'true', '--freeze_aligner', 'true',
           '--torch_dtype', 'bfloat16', '--bf16', 'true', '--attn_impl', 'sdpa', '--gradient_checkpointing', 'true',
           '--per_device_train_batch_size', str(args.batch_size), '--gradient_accumulation_steps', str(args.grad_accum),
           '--num_train_epochs', '1', '--learning_rate', str(args.learning_rate), '--max_length', str(args.max_length),
           '--lr_scheduler_type', 'cosine', '--warmup_ratio', '0.03', '--weight_decay', '0.01' if args.prism_epoch else '0.1',
           '--optim', 'adamw_torch_fused', '--adam_beta1', '0.9', '--adam_beta2', '0.999' if args.prism_epoch else '0.95',
           '--max_grad_norm', '1', '--save_strategy', 'steps', '--save_steps', '500', '--save_total_limit', '2',
           '--eval_strategy', 'no', '--report_to', 'none', '--logging_steps', '10', '--seed', '42', '--data_seed', '42',
           '--dataloader_num_workers', '0', '--output_dir', str(output), '--add_version', 'false']
    plugins = []
    if args.prism_epoch:
        plugins.append(str(SCRIPTS/'prism_epoch_optimizer.py'))
        cmd += ['--optimizer', 'prism_epoch_adamw',
                '--dataset_shuffle', 'false', '--train_dataloader_shuffle', 'false']
    if args.max_steps:
        plugins.append(str(SCRIPTS/'one_epoch_guard.py'))
        cmd += ['--max_steps', str(args.max_steps), '--callbacks', 'one_epoch_guard']
    if args.dynamic_batch:
        plugins.append(str(SCRIPTS/'dynamic_microbatch.py'))
    if plugins:
        cmd += ['--external_plugins', *plugins]
    if resume:
        cmd += ['--resume_from_checkpoint', str(resume)]
    env = {'IMAGE_MIN_TOKEN_NUM': '64', 'IMAGE_MAX_TOKEN_NUM': '1024'}
    if args.dynamic_batch:
        env['DATA_SELECT_MICROBATCH_TOKENS'] = str(args.dynamic_batch)
    if args.local_only:
        env['HF_HUB_OFFLINE'] = '1'
    if args.cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
        cmd += ['--use_cpu', 'true']
    if args.print_command:
        print(f'cd {shlex.quote(str(dataset.parent))} && '
              + shlex.join(['env', *(f'{k}={v}' for k, v in env.items()), *cmd]))
        return
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    print(f'Training on {dataset}\nOutput: {output}', flush=True)
    os.chdir(dataset.parent)  # External JSONLs can reference images next to the file.
    os.execve(sys.executable, cmd, {**os.environ, **env})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog='To select data from labels, run scripts/prepare_subset.py first.')
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument('--data-dir', type=Path, help='Prepared directory containing train.jsonl')
    data.add_argument('--dataset', type=Path, help='Prepared training JSONL file')
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model', help='Local base model, full checkpoint, LoRA checkpoint, or base model Hub ID')
    models.add_argument('--model-dir', help='Local model directory (compatible with previous launchers)')
    parser.add_argument('--model-type', help='Override the ms-swift model type if inference is ambiguous')
    parser.add_argument('--template', help='Prompt template for models with multiple ms-swift templates')
    parser.add_argument('--init-adapter', type=Path, help='Start a new run with this LoRA on the specified base')
    parser.add_argument('--resume-from-checkpoint', type=Path, help='Continue the optimizer and step of the same run')
    parser.add_argument('--output-dir', type=Path, help='Fresh run directory (default: unique subdirectory of runs/)')
    parser.add_argument('--epochs', type=float, default=1, help='Fixed at one epoch')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    add_batch_options(parser)
    parser.add_argument('--grad-accum', type=positive, help='Logical batches per update (default: 16, or max(1, 16 // batch-size) in dynamic mode)')
    parser.add_argument('--max-length', type=positive, default=32768)
    parser.add_argument('--max-steps', type=positive, help='Shorten training for a smoke test')
    parser.add_argument('--local-only', action='store_true', help='Offline training with a local model directory')
    parser.add_argument('--cpu', action='store_true', help='Use CPU for a small smoke test')
    parser.add_argument('--prism-epoch', action='store_true', help='Use an already ordered epoch and the historic PRISM schedule')
    parser.add_argument('--print-command', action='store_true', help='Print the resolved command without starting training')
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 8 if args.dynamic_batch else 1
    if args.grad_accum is None:
        args.grad_accum = max(1, 16 // args.batch_size) if args.dynamic_batch else 16
    try:
        train(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

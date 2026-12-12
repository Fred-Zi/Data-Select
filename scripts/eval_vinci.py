#!/usr/bin/env python3
"""Evaluate a Qwen3-VL LoRA on the public VinciCoder benchmark tasks."""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation' / 'vinci'))
SPLITS = ('chart600', 'chart1800', 'svg', 'web', 'plot', 'chem')
DEFAULT_BASE_REV = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def model_path(value, *, adapter):
    path = Path(value).expanduser()
    if path.is_dir():
        return path.resolve()
    if value.startswith('https://'):
        link = urlsplit(value)
        if link.netloc != 'huggingface.co' or link.query or link.fragment:
            raise ValueError('Use a local directory, Hub repo ID, or https://huggingface.co/owner/repo.')
        value = link.path.strip('/')
    match = re.fullmatch(r'([\w.-]+/[\w.-]+)(?:@([^\s]+))?', value)
    if not match or any(p in ('.', '..') for p in value.split('/')):
        raise ValueError(f'Model or adapter directory not found: {path}')
    from huggingface_hub import snapshot_download
    repo, revision = match.groups()
    if not adapter and repo == 'Qwen/Qwen3-VL-8B-Instruct' and not revision:
        revision = DEFAULT_BASE_REV
    if adapter:
        patterns = ['adapter_model.safetensors', 'adapter_config.json']
    else:
        patterns = ['*.json', '*.safetensors', '*.jinja', '*.txt', '*.tiktoken', '*.model']
    return Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns)).resolve()


def validate_models(base, adapter):
    if not (base / 'config.json').is_file():
        raise ValueError(f'Base model config.json is missing from {base}.')
    if json.loads((base / 'config.json').read_bytes()).get('model_type') != 'qwen3_vl':
        raise ValueError('This benchmark runner expects a Qwen3-VL base and a matching PEFT LoRA.')
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        p = adapter / name
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f'Missing {p}. Pass the checkpoint-N directory containing the trained adapter.')
    if json.loads((adapter / 'adapter_config.json').read_bytes()).get('peft_type', '').upper() != 'LORA':
        raise ValueError(f'{adapter} is not a PEFT LoRA adapter.')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', '--model', help='Local Qwen3-VL directory or Hugging Face model ID')
    p.add_argument('--lora-ckpt', '--checkpoint', help='Local checkpoint-N directory or Hub adapter ID')
    p.add_argument('--api-key', nargs='?', const='', metavar='KEY',
                   help='With no value, prompt without echo. Default: VINCI_JUDGE_API_KEY or POIXE_API_KEY.')
    p.add_argument('--judge-model', default='gpt-6-luna')
    p.add_argument('--judge-base-url', default='https://api.poixe.com/v1',
                   help='OpenAI-compatible API root for Chart High-L')
    p.add_argument('--phase', choices=('all', 'prepare', 'generate', 'score', 'judge'), default='all')
    p.add_argument('--num-gpus', type=positive, default=1,
                   help='Number of visible GPUs for inference on one node (default: 1).')
    p.add_argument('--batch-size', '--per-device-batch-size', type=positive, default=1,
                   help='Maximum number of distinct inputs decoded together on each GPU (default: 1).')
    p.add_argument('--score-backend', choices=('native', 'docker', 'apptainer'),
                   help='Local metric runner. Default: native; an existing custom scorer image or SIF selects its engine.')
    p.add_argument('--native-dir', type=Path,
                   help='Scoring installation created by setup_vinci_native.py (default: VINCI_NATIVE_ROOT or work/vinci-eval/native).')
    p.add_argument('--inputs', type=Path, default=Path('work/vinci-eval/inputs'),
                   help='Cache of prepared benchmark data (downloaded when missing)')
    p.add_argument('--output-dir', type=Path, help='Run directory. Reuse this path to resume.')
    p.add_argument('--splits', choices=SPLITS, nargs='+', default=list(SPLITS))
    p.add_argument('--limit', type=positive, help='First N examples per requested split; default: full split')
    args = p.parse_args()
    if args.native_dir is not None:
        if args.score_backend in ('docker', 'apptainer'):
            p.error('--native-dir requires the native scoring backend.')
        args.score_backend = 'native'
    if len(set(args.splits)) != len(args.splits):
        p.error('Each split should be requested once.')
    if args.phase in ('all', 'generate') and not (args.base_model and args.lora_ckpt):
        p.error('Provide both --base-model and --lora-ckpt for inference.')
    if args.phase in ('score', 'judge') and not args.output_dir:
        p.error(f'Use --output-dir to select the run to {args.phase}.')
    if args.phase == 'judge':
        args.splits = [split for split in args.splits if split.startswith('chart')]
        if not args.splits:
            p.error('--phase judge requires chart600 or chart1800.')
    return args


def main():
    args = parse_args()
    # Keep judge credentials out of setup tools, downloaded code, rendering workers and inference children.
    env_key = os.environ.pop('VINCI_JUDGE_API_KEY', None) or ''
    poixe_key = os.environ.pop('POIXE_API_KEY', None) or ''
    needs_judge = args.phase in ('all', 'judge') and any(s.startswith('chart') for s in args.splits)
    key = args.api_key if args.api_key is not None else env_key or poixe_key
    if needs_judge and not key and sys.stdin.isatty():
        key = getpass.getpass('Chart judge API key (hidden): ').strip()
        if not key:
            raise ValueError('Missing chart judge API key.')
    elif needs_judge and not key and args.phase == 'all':
        raise ValueError('Set VINCI_JUDGE_API_KEY or POIXE_API_KEY for noninteractive Chart High-L judging.')
    inputs = args.inputs.expanduser().resolve()
    if args.phase in ('all', 'generate'):
        base = model_path(args.base_model, adapter=False)
        adapter = model_path(args.lora_ckpt, adapter=True)
        validate_models(base, adapter)
        if args.output_dir is None:
            run_id = hashlib.sha256(f'{base}\n{adapter}'.encode()).hexdigest()[:10]
            suffix = f'-b{args.batch_size}' if args.batch_size > 1 else ''
            args.output_dir = Path('runs/vinci-eval') / f'{adapter.name}-{run_id}{suffix}'
        print(f'Base: {base}\nLoRA: {adapter}', flush=True)
    if args.phase != 'all':
        from inputs import prepare_inputs
        prepare_inputs(inputs, args.splits)
    if args.phase == 'prepare':
        print(f'Inputs: {inputs}')
        return
    out = args.output_dir.expanduser().resolve()
    print(f'Results: {out}', flush=True)
    runtime = None
    if args.phase in ('all', 'score'):
        from score import ensure_runtime
        runtime = ensure_runtime(out, backend=args.score_backend, native_dir=args.native_dir)
    if args.phase == 'all':
        # Release GPU and CPU model memory before scoring. Only the parent needs the API key.
        cmd = [sys.executable, str(Path(__file__).resolve()), '--phase', 'generate',
               '--base-model', str(base), '--lora-ckpt', str(adapter), '--inputs', str(inputs),
               '--output-dir', str(out), '--num-gpus', str(args.num_gpus),
               '--batch-size', str(args.batch_size), '--splits', *args.splits]
        if args.limit is not None:
            cmd += ['--limit', str(args.limit)]
        subprocess.run(cmd, check=True)
    elif args.phase == 'generate':
        if args.num_gpus == 1 and args.batch_size == 1:
            from generate import generate
            generate(base, adapter, inputs, out, args.splits, args.limit)
        else:
            from parallel_generate import generate_parallel
            generate_parallel(base, adapter, inputs, out, args.splits, args.limit,
                              num_gpus=args.num_gpus, batch_size=args.batch_size)
    if args.phase in ('all', 'score'):
        from score import score
        score(inputs, out, args.splits, args.limit, runtime=runtime)
    if needs_judge:
        from judge import judge
        judge(inputs, out, args.splits, args.limit, api_key=key,
              base_url=args.judge_base_url, model=args.judge_model)
    if args.phase in ('all', 'score', 'judge'):
        print(f'Metrics: {out / "metrics.csv"}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f'Evaluation failed: {exc}') from None

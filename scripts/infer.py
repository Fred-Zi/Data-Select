#!/usr/bin/env python3
"""Generate resumable Vinci predictions for one Qwen3-VL LoRA, compatible with eval/vinci."""
import argparse
import json
import os
from pathlib import Path
import sys

# Keep the decoder sources byte-identical to eval/vinci. Their hashes are part
# of the resume check for both single-example and batched predictions.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.vinci.inputs import SPLITS, prepare_inputs


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def validate_models(base, adapter):
    for path in (base / 'config.json', adapter / 'adapter_config.json', adapter / 'adapter_model.safetensors'):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty {path}. Supply local model and LoRA checkpoint directories.')
    if json.loads((base / 'config.json').read_bytes()).get('model_type') != 'qwen3_vl':
        raise ValueError(f'{base} is not a Qwen3-VL model')
    if json.loads((adapter / 'adapter_config.json').read_bytes()).get('peft_type', '').upper() != 'LORA':
        raise ValueError(f'{adapter} is not a PEFT LoRA checkpoint')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', type=Path, help='Local Qwen3-VL base model directory')
    p.add_argument('--lora-ckpt', type=Path, help='Local PEFT checkpoint, e.g. runs/icons/checkpoint-30pct')
    p.add_argument('--output-dir', type=Path, help='Use one directory per checkpoint. Rerun to resume.')
    p.add_argument('--num-gpus', type=positive, default=1, help='Number of visible GPUs on one node')
    p.add_argument('--batch-size', type=positive, default=1, help='Examples per GPU per generation call')
    p.add_argument('--inputs', type=Path, default=Path('work/vinci-eval/inputs'),
                   help='Shared prepared benchmark cache (default: work/vinci-eval/inputs)')
    p.add_argument('--prepare-only', action='store_true', help='Only prepare and verify the benchmark inputs')
    p.add_argument('--local-only', action='store_true', help='Require prepared --inputs. Never download.')
    p.add_argument('--splits', choices=SPLITS, nargs='+', default=list(SPLITS))
    p.add_argument('--limit', type=positive, help='Only save the first N predictions per requested split')
    args = p.parse_args(argv)
    if len(set(args.splits)) != len(args.splits):
        p.error('Each split should be requested once.')
    if not args.prepare_only:
        if not (args.base_model and args.lora_ckpt and args.output_dir):
            p.error('Provide --base-model, --lora-ckpt and --output-dir or use --prepare-only.')
        base = args.base_model.expanduser().resolve()
        adapter = args.lora_ckpt.expanduser().resolve()
        out = args.output_dir.expanduser().resolve()
        validate_models(base, adapter)
    # Generation and input preparation never call the judge.
    for name in ('VINCI_JUDGE_API_KEY', 'POIXE_API_KEY'):
        os.environ.pop(name, None)
    inputs = prepare_inputs(args.inputs, args.splits, offline=args.local_only)
    print(f'Inputs: {inputs}', flush=True)
    if args.prepare_only:
        return

    from evaluation.vinci.parallel_generate import generate_parallel
    print(f'Base: {base}\nLoRA: {adapter}\nResults: {out}', flush=True)
    generate_parallel(base, adapter, inputs, out, args.splits, args.limit,
                      num_gpus=args.num_gpus, batch_size=args.batch_size)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f'Inference failed: {exc}') from None

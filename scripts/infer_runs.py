#!/usr/bin/env python3
"""Generate predictions for saved vinci30 milestones, one model at a time."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

METHODS = ('icons', 'tive', 'random', 'perplexity', 'coincide', 'scalselect', 'self-filter', 'datatailor')
MILESTONES = (10, 20, 30)
INFER = Path(__file__).with_name('infer.py')


def jobs(runs, output, methods, percents, only_ready=False):
    pending = []
    missing = []
    for method in methods:
        for pct in percents:
            folder = runs / method / f'checkpoint-{pct}pct'
            progress = folder / 'progress.json'
            if not progress.is_file():
                missing.append(str(folder))
                continue
            state = json.loads(progress.read_bytes())
            config = state['run']
            if (config['method'] != method or config['milestones'].get(str(state['global_step'])) != pct
                    or config['ends'] != [150586, 301173, 451759]):
                raise ValueError(f'Unexpected method, step or training budget in {progress}')
            for name in ('adapter_config.json', 'adapter_model.safetensors'):
                if not (folder / name).is_file():
                    raise FileNotFoundError(folder / name)
            pending.append((folder, output / method / folder.name))
    if missing:
        if not only_ready or not pending:
            raise FileNotFoundError('Missing checkpoints: ' + ', '.join(missing))
        print('Not ready, rerun later: ' + ', '.join(missing), flush=True)
    return pending


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-model', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, required=True)
    p.add_argument('--percents', type=int, nargs='+', choices=MILESTONES, default=MILESTONES)
    p.add_argument('--runs-root', type=Path, default=Path('runs/vinci30'))
    p.add_argument('--predictions-root', type=Path, default=Path('runs/vinci30-inference'))
    p.add_argument('--inputs', type=Path, default=Path('work/vinci-eval/inputs'))
    p.add_argument('--num-gpus', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1, help='Generation batch per GPU')
    p.add_argument('--local-only', action='store_true', help='Use already prepared benchmark inputs')
    p.add_argument('--only-ready', action='store_true', help='Skip missing checkpoints in this invocation')
    p.add_argument('--plan', action='store_true', help='Check saved checkpoints without starting generation')
    a = p.parse_args(argv)
    if min(a.num_gpus, a.batch_size) < 1:
        p.error('GPU count and inference batch must be positive')
    if a.runs_root.resolve() == a.predictions_root.resolve():
        p.error('Use separate directories for training and inference')
    queue = jobs(a.runs_root, a.predictions_root, dict.fromkeys(a.methods), dict.fromkeys(a.percents), a.only_ready)
    for i, (ckpt, out) in enumerate(queue, 1):
        print(f'[{i}/{len(queue)}] {ckpt} -> {out}', flush=True)
        if not a.plan:
            cmd = [sys.executable, '-u', INFER, '--base-model', a.base_model, '--lora-ckpt', ckpt,
                   '--output-dir', out, '--inputs', a.inputs, '--num-gpus', str(a.num_gpus),
                   '--batch-size', str(a.batch_size)]
            if a.local_only:
                cmd.append('--local-only')
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'Cannot queue inference: {exc}') from None

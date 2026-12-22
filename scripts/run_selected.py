"""Run ICONS and/or TIVE with the precomputed migration/tive-icons Vinci scores."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from schedule import Schedule
from selection_labels import CUTS, POOLS, ROOT, export
from prepare_subset import DEFAULT_METHOD, prepare

HERE = ROOT / 'scripts'


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return x


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', '--method', nargs='+', choices=POOLS, default=[DEFAULT_METHOD])
    p.add_argument('--phase', choices=('labels', 'train', 'all'), default='train',
                   help='all trains the methods sequentially, then runs inference on all milestones')
    p.add_argument('--state-root', type=Path, default=Path('work/selection'))
    p.add_argument('--labels-root', type=Path, default=Path('work/vinci30-labels'))
    p.add_argument('--data-root', type=Path, default=Path('work/vinci30'))
    p.add_argument('--runs-root', type=Path, default=Path('runs/vinci30'))
    p.add_argument('--state-dir', type=Path, help='Single method only, e.g. work/selection/icons')
    p.add_argument('--data-dir', type=Path, help='Prepared data for a single method')
    p.add_argument('--output-dir', type=Path, help='Training output for a single method')
    p.add_argument('--raw-dir', action='append', default=[])
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--local-only', action='store_true', help='Offline for both training and evaluation inputs')
    p.add_argument('--raw-local-only', action='store_true', help='Only require local training Parquet files')
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--num-gpus', type=positive, default=1)
    p.add_argument('--batch-size', type=positive, default=1, help='Training microbatch limit per GPU')
    p.add_argument('--grad-accum', type=positive)
    p.add_argument('--dynamic-batch', type=int, default=8192)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-steps', type=positive, default=500)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, choices=(10, 20, 30), default=30)
    p.add_argument('--plan', action='store_true', help='Show paths and step counts without reading data')
    p.add_argument('--inputs', type=Path, default=Path('work/vinci-eval/inputs'))
    p.add_argument('--predictions-root', type=Path, default=Path('runs/vinci30-inference'))
    p.add_argument('--infer-batch-size', type=positive, default=1)
    a = p.parse_args(argv)
    if len(set(a.methods)) != len(a.methods):
        p.error('Duplicate method')
    if len(a.methods) > 1 and (a.state_dir or a.data_dir or a.output_dir):
        p.error('For multiple methods use --state-root, --data-root and --runs-root')
    if a.grad_accum is None:
        a.grad_accum = max(1, 16 // (a.num_gpus * a.batch_size))
    if a.dynamic_batch < 0 or a.seed < 0 or not 0 < a.lr < 1:
        p.error('Invalid training parameters')
    if not a.plan and a.phase != 'labels' and (not a.model_dir or not (a.model_dir/'config.json').is_file()):
        p.error('Set --model-dir to the local Qwen3-VL model directory')
    return a


def main(argv=None):
    a = parse(argv)
    schedule = Schedule(CUTS, a.num_gpus * a.batch_size * a.grad_accum, a.seed)
    queue = []
    for method in a.methods:
        state = a.state_dir or a.state_root / method
        labels = a.labels_root / method
        data = a.data_dir or a.data_root / method
        out = a.output_dir or a.runs_root / method
        if len({p.resolve() for p in (state, labels, data, out, a.predictions_root / method)}) != 5:
            raise ValueError('Selection, labels, training data, checkpoints and predictions need separate paths')
        print(json.dumps(dict(method=method, phase=a.phase, state=str(state), labels=str(labels),
                              data=str(data), checkpoints=str(out), predictions=str(a.predictions_root / method),
                              cumulative=CUTS, global_batch=schedule.global_batch,
                              step_to_percent=schedule.milestones())), flush=True)
        queue.append((method, state, labels, data, out))
    if a.plan:
        return

    # Check both selections before tying up a GPU for the first epoch.
    for method, state, labels, _, _ in queue:
        export(method, state, labels)
    if a.phase == 'labels':
        return

    for method, _, labels, data, out in queue:
        path = labels / 'vinci.tsv.gz'
        prepare(path, data, cache_dir=a.cache_dir, local_only=a.local_only or a.raw_local_only, raw_dirs=a.raw_dir)
        command = [sys.executable, '-u', HERE / 'train.py', '--labels', path, '--model-dir', a.model_dir,
                   '--data-dir', data, '--output-dir', out, '--num-gpus', str(a.num_gpus),
                   '--batch-size', str(a.batch_size), '--grad-accum', str(a.grad_accum),
                   '--dynamic-batch', str(a.dynamic_batch), '--save-steps', str(a.save_steps),
                   '--lr', str(a.lr), '--seed', str(a.seed), '--stop-after', str(a.stop_after)]
        if a.resume:
            command.append('--resume')
        print(f'Starting {method} SFT', flush=True)
        subprocess.run(command, check=True)

    if a.phase == 'all':
        for method, _, _, _, out in queue:
            for pct in range(10, a.stop_after + 1, 10):
                name = f'checkpoint-{pct}pct'
                target = a.predictions_root / method / name
                command = [sys.executable, '-u', HERE / 'infer.py', '--base-model', a.model_dir,
                           '--lora-ckpt', out / name, '--output-dir', target, '--inputs', a.inputs,
                           '--num-gpus', str(a.num_gpus), '--batch-size', str(a.infer_batch_size)]
                if a.local_only:
                    command.append('--local-only')
                print(f'Starting {method} inference at {pct}%', flush=True)
                subprocess.run(command, check=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f'Vinci run failed: {exc}') from None

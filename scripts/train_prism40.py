#!/usr/bin/env python3
"""Train PRISM Top40 for one epoch on VinciCoder, visual JanusCode, or each in sequence."""
import argparse
import fcntl
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from prepare_subset import read_manifest, sha256
from train_sft import add_batch_options

SCRIPTS = Path(__file__).resolve().parent
LABELS = SCRIPTS.parent / 'selection-labels/prism'
SOURCES = ('VinciCoder', 'JanusCode')
REFERENCE_BATCH = 16


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def epoch_file(directory, output, prepared, labels_sha, count, effective_batch):
    """Materialize one fixed permutation plus tail padding; keep only offsets in RAM."""
    import numpy as np

    if prepared['labels_sha256'] != labels_sha or prepared['count'] != count:
        raise ValueError(f'{directory}: existing subset differs from requested labels or --limit')
    src = directory / 'train.jsonl'
    if sha256(src) != prepared['train_sha256']:
        raise ValueError(f'{src}: prepared sample checksum mismatch')
    receipt = output.with_suffix('.json')
    if receipt.exists() and output.exists():
        meta = read_json(receipt)
        if meta['train_sha256'] == prepared['train_sha256'] and sha256(output) == meta['sha256']:
            return output
        raise ValueError(f'{receipt}: ordered epoch checksum mismatch')

    # Historical train30.py uses SeedSequence([42, epoch]), then wraps the last
    # effective batch to the start of the same shuffle. The JSONL is in rank order.
    order = np.random.default_rng(np.random.SeedSequence([42, 0])).permutation(count)
    padded = math.ceil(count / effective_batch) * effective_batch
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp')
    with src.open('rb') as stream, tmp.open('wb') as writer:
        offsets = [0]
        for line in stream:
            offsets.append(offsets[-1] + len(line))
        if len(offsets) != count + 1:
            raise ValueError(f'{src}: expected {count} records')
        for pos in range(padded):
            index = int(order[pos % count])
            stream.seek(offsets[index])
            writer.write(stream.read(offsets[index + 1] - offsets[index]))
    tmp.replace(output)
    write_json(receipt, dict(selected=count, training_positions=padded, padding=padded-count,
                             train_sha256=prepared['train_sha256'], sha256=sha256(output)))
    return output


def checkpoint_step(path, world):
    match = re.fullmatch(r'checkpoint-(\d+)', path.name)
    if not match or not path.is_dir():
        return 0
    rng = ['rng_state.pth'] if world == 1 else [f'rng_state_{i}.pth' for i in range(world)]
    needed = ['adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt', 'scheduler.pt',
              'trainer_state.json', *rng]
    if not all((path/name).is_file() and (path/name).stat().st_size for name in needed):
        return 0
    try:
        global_step = read_json(path/'trainer_state.json')['global_step']
    except (ValueError, KeyError):
        return 0
    return global_step if global_step == int(match[1]) else 0


def subset_ready(directory):
    if not directory.exists() and not directory.is_symlink():
        return False
    if directory.is_dir():
        if not directory.is_symlink() and not any(directory.iterdir()):
            return False
        if (directory/'prepared.json').is_file() and (directory/'train.jsonl').is_file():
            return True
    raise ValueError(f'{directory}: incomplete prepared subset; expected prepared.json and train.jsonl. '
                     'Use a new prepared directory or restore the missing files.')


def ensure_subset(args, labels, directory):
    if subset_ready(directory):
        print(f'Using prepared data: {directory / "train.jsonl"}', flush=True)
        return
    if args.prepared_dir and not args.raw_dir:
        raise ValueError(f'{directory}: missing prepared data; pass --raw-dir with the original dataset to prepare it')

    cmd = [sys.executable, str(SCRIPTS/'prepare_subset.py'), '--labels', str(labels), '--output-dir', str(directory)]
    for raw_dir in args.raw_dir:
        cmd += ['--raw-dir', str(raw_dir)]
    if args.limit is not None:
        cmd += ['--limit', str(args.limit)]
    if args.cache_dir:
        cmd += ['--cache-dir', str(args.cache_dir)]
    if args.local_only:
        cmd += ['--local-only']
    if args.print_command:
        print(shlex.join(cmd), flush=True)
        return

    # Two experiments may populate the same prepared root from separate work dirs.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f'.{directory.name}.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if subset_ready(directory):
            print(f'Using prepared data: {directory / "train.jsonl"}', flush=True)
            return
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def stage(args, source, parent, world, train=True):
    prepared = (args.prepared_dir or args.work_dir / 'prepared') / source
    run = args.work_dir / 'runs' / source
    labels = LABELS / f'{source}-top40.tsv.gz'
    entry, _ = read_manifest(labels)
    count = args.limit if args.limit is not None else entry['count']
    if not 1 <= count <= entry['count']:
        raise ValueError(f'--limit must be in [1,{entry["count"]}]')
    effective_batch = world * args.batch_size * args.grad_accum
    steps = math.ceil(count / effective_batch)
    final = run / f'checkpoint-{steps}'
    parent_sha = None
    if parent is not None and not args.print_command:
        parent_sha = sha256(parent/'adapter_model.safetensors')
    contract = dict(protocol='prism40-swift-epoch-v1', source=source, labels_sha256=entry['sha256'],
                    selected=count, steps=steps, world_size=world, cpu=args.cpu,
                    batch_size=args.batch_size, grad_accum=args.grad_accum, effective_batch=effective_batch,
                    model=str(args.model_dir) if args.model_dir else 'Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
                    parent_adapter_sha256=parent_sha)
    stamp = args.work_dir / f'{source}.run.json'
    done = args.work_dir / f'{source}.complete.json'
    previous_train_sha = None
    if not args.print_command:
        if stamp.exists():
            previous = read_json(stamp)
            previous_train_sha = previous.pop('train_sha256', None)
            # The first release used one sample per GPU and a global batch of 16.
            if 'batch_size' not in previous:
                previous.update(batch_size=1, grad_accum=REFERENCE_BATCH // previous['world_size'],
                                effective_batch=REFERENCE_BATCH)
            if previous != contract:
                raise ValueError(f'{stamp}: incompatible run; use the same options or a new --work-dir')
        if (done.exists() or run.exists()) and not stamp.is_file():
            raise ValueError(f'{stamp}: missing run provenance')
        if done.exists():
            if checkpoint_step(final, world) != steps or read_json(done)['adapter_sha256'] != sha256(final/'adapter_model.safetensors'):
                raise ValueError(f'{final}: completed checkpoint verification failed')
            print(f'Verified completed {source}: {final}', flush=True)
            return final
        if not train:
            raise ValueError(f'Run --stage vinci first; missing {done}')
    if not train:
        return final

    ensure_subset(args, labels, prepared)
    epoch_dir = args.work_dir / 'epochs' / source if args.prepared_dir else prepared
    epoch = epoch_dir / f'epoch-seed42-b{effective_batch}.jsonl'
    if not args.print_command:
        metadata = read_json(prepared/'prepared.json')
        if previous_train_sha is None and run.exists():
            # Older runs kept the input checksum in the ordered epoch receipt.
            receipt = args.work_dir / 'prepared' / source / epoch.with_suffix('.json').name
            if receipt.is_file():
                previous_train_sha = read_json(receipt)['train_sha256']
        if previous_train_sha and previous_train_sha != metadata['train_sha256']:
            raise ValueError(f'{prepared}: input differs from the previous run; use a new --work-dir')
        epoch_file(prepared, epoch, metadata, entry['sha256'], count, effective_batch)
        write_json(stamp, dict(contract, train_sha256=metadata['train_sha256']))
    cmd = ['bash', str(SCRIPTS/'train_sft.sh'), '--dataset', str(epoch), '--output-dir', str(run),
           '--epochs', '1', '--prism-epoch', '--batch-size', str(args.batch_size),
           '--grad-accum', str(args.grad_accum)]
    if args.dynamic_batch:
        cmd += ['--dynamic-batch', str(args.dynamic_batch)]
    if args.model_dir:
        cmd += ['--model-dir', str(args.model_dir)]
    if args.cpu:
        cmd += ['--cpu']
    if args.local_only:
        cmd += ['--local-only']
    if run.exists():
        if not args.resume:
            raise ValueError(f'{run} exists; use --resume to continue the same run')
        latest = max((checkpoint_step(p, world) for p in run.glob('checkpoint-*')), default=0)
        if latest <= 0 or latest > steps:
            raise ValueError(f'{run}: no usable checkpoint; move the run directory aside to restart this stage')
        cmd += ['--resume-from-checkpoint', str(run/f'checkpoint-{latest}')]
    elif parent is not None:
        cmd += ['--init-adapter', str(parent)]
    print(f'{source}: {count} selected, effective batch {effective_batch} '
          f'({world} processes x {args.batch_size} samples x {args.grad_accum} accumulation), '
          f'{steps*effective_batch-count} padded positions, {steps} updates', flush=True)
    print(shlex.join(cmd), flush=True)
    if args.print_command:
        return final
    if not (args.resume and checkpoint_step(final, world) == steps):
        subprocess.run(cmd, check=True)
    if checkpoint_step(final, world) != steps:
        raise ValueError(f'Expected complete optimizer and adapter at {final}')
    state = read_json(final/'trainer_state.json')
    if state['epoch'] < 1 - 1e-6 or state['max_steps'] != steps:
        raise ValueError(f'{final}: trainer did not complete the expected one epoch')
    write_json(done, dict(steps=steps, adapter_sha256=sha256(final/'adapter_model.safetensors'),
                          checkpoint=str(final), parent_adapter_sha256=parent_sha))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True, type=Path, help='Directory for training outputs and run state')
    parser.add_argument('--raw-dir', action='append', type=Path, default=[], metavar='PATH',
                        help='Local original dataset directory or common parent. Repeat for separate locations. '
                             'Used only to build missing subsets.')
    parser.add_argument('--prepared-dir', '--data-dir', type=Path,
                        help='Reuse prepared VinciCoder/ and JanusCode/ subsets here. With --raw-dir, '
                             'build missing subsets here. Defaults to WORK_DIR/prepared.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--train-source', choices=['vinci', 'janus', 'both'],
                           help='Train a single source from the base model, or train Vinci then Janus (default: both)')
    selection.add_argument('--stage', choices=['all', 'vinci', 'janus'],
                           help='Run part of the sequential experiment. The Janus stage requires a completed Vinci run.')
    parser.add_argument('--limit', type=int, help='Smoke test using the first N labels of each source')
    add_batch_options(parser)
    parser.add_argument('--grad-accum', type=int,
                        help='Gradient accumulation steps (default: max(1, 16 // (processes * batch-size)))')
    parser.add_argument('--model-dir', type=Path, help='Local Qwen3-VL base model (defaults to the pinned Hub model)')
    parser.add_argument('--cache-dir', type=Path, help='Hugging Face Hub dataset cache')
    parser.add_argument('--local-only', action='store_true', help='Use cached shards and --model-dir')
    parser.add_argument('--resume', action='store_true', help='Continue interrupted stages from complete optimizer checkpoints')
    parser.add_argument('--print-command', action='store_true', help='Preview preparation and training for the selected sources')
    parser.add_argument('--cpu', action='store_true', help='Test with a small local model on CPU')
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 8 if args.dynamic_batch else 1
    sources = {'vinci': SOURCES[:1], 'janus': SOURCES[1:]}.get(args.train_source or args.stage, SOURCES)
    args.work_dir = args.work_dir.resolve()
    if args.prepared_dir is not None:
        args.prepared_dir = args.prepared_dir.resolve()
        output_roots = [(args.work_dir / name).resolve() for name in ('epochs', 'runs')]
        if args.work_dir.is_relative_to(args.prepared_dir) or any(
                out.is_relative_to(args.prepared_dir) or args.prepared_dir.is_relative_to(out) for out in output_roots):
            parser.error('choose separate directories for --prepared-dir and training outputs under --work-dir')
    if args.prepared_dir and not args.raw_dir:
        for source in sources:
            if not args.print_command and (args.work_dir / f'{source}.complete.json').is_file():
                continue
            for filename in ('prepared.json', 'train.jsonl'):
                expected = args.prepared_dir / source / filename
                if not expected.is_file():
                    parser.error(f'missing {expected}; pass --raw-dir with the original dataset to prepare this source')
    if args.model_dir:
        args.model_dir = args.model_dir.resolve(strict=True)
    if args.local_only and not args.model_dir:
        parser.error('--local-only requires --model-dir')
    world = int(os.environ.get('NPROC_PER_NODE', '1'))
    if int(os.environ.get('NNODES', '1')) != 1 or world < 1 or (args.cpu and world != 1):
        parser.error('single-node training requires a positive NPROC_PER_NODE (CPU smoke: 1)')
    if args.batch_size < 1 or (args.grad_accum is not None and args.grad_accum < 1):
        parser.error('--batch-size and --grad-accum must be positive integers')
    if args.grad_accum is None:
        args.grad_accum = max(1, REFERENCE_BATCH // (world * args.batch_size))
    if not args.cpu:
        visible = os.environ.setdefault('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(world))))
        if len(visible.split(',')) != world or not visible.strip():
            parser.error('set NPROC_PER_NODE to the number of CUDA_VISIBLE_DEVICES')

    def execute():
        if sources == SOURCES:
            janus_stamp = args.work_dir / 'JanusCode.run.json'
            if janus_stamp.is_file() and read_json(janus_stamp)['parent_adapter_sha256'] is None:
                raise ValueError(f'{janus_stamp}: JanusCode was initialized from the base model; '
                                 'use a new --work-dir for the sequential experiment')
        parent = None
        if args.stage == 'janus':
            parent = stage(args, SOURCES[0], None, world, train=False)
        for source in sources:
            parent = stage(args, source, parent, world)
            print(f'{source} epoch-end adapter: {parent}', flush=True)

    if args.print_command:
        execute()
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        with (args.work_dir/'.train.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute()


if __name__ == '__main__':
    main()

"""Run disjoint frozen feature blocks on the GPUs allocated to one Linux node."""

from contextlib import contextmanager, nullcontext
import argparse
import fcntl
import multiprocessing
import os
from pathlib import Path


@contextmanager
def state_lock(state_dir):
    """Serialize planning, local workers and publication in one method's state directory."""
    path = Path(state_dir) / '.local-selection.lock'
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another selection process holds {path}') from exc
        yield


def visible_devices(count):
    import torch

    available = torch.cuda.device_count()
    if not 1 <= count <= available:
        raise ValueError(f'Requested {count} GPUs, but {available} are visible to this job.')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        return [str(i) for i in range(count)]
    return [device.strip() for device in mask.split(',')][:count]


def batch_sizes(value):
    try:
        sizes = tuple(int(v) for v in value.split(','))
        if min(sizes) < 1:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected a positive integer or comma-separated GPU batch sizes') from exc
    return sizes


def add_feature_options(parser):
    parser.add_argument('--batch-size', '--per-gpu-batch-size', type=batch_sizes, default=(1,),
                        help='Scoring examples per GPU, e.g. 2 or 2,2,4,4 in visible device order')
    parser.add_argument('--no-progress', action='store_true', help='Use block logs instead of tqdm')


def validate_batches(parser, args):
    if len(args.batch_size) == 1:
        args.batch_size *= args.num_gpus
    if len(args.batch_size) != args.num_gpus:
        parser.error('Provide one --batch-size or one value per requested GPU')
    if args.stage in ('final', 'dev') and any(b != 1 for b in args.batch_size):
        parser.error('--batch-size configures selection only, not historical final/dev')


def saved_rows(folder, total, missing, row_bytes, block=128):
    saved = total - sum(min(block, total - i * block) for i in missing)
    # Only missing blocks contribute journal rows. A published NPZ wins over a leftover journal.
    pending = set(missing)
    for path in folder.glob('*.partial'):
        if path.stem.isdigit() and int(path.stem) in pending:
            count = path.stat().st_size // row_bytes
            if count > min(block, total - int(path.stem) * block):
                raise ValueError(f'Overlong partial block: {path}')
            saved += count
    return saved


def row_saved(args):
    if getattr(args, 'counters', None) is not None:
        args.counters[args.rank] += 1


def run_features(name, missing, limit, total, row_bytes, worker, args):
    folder = args.output / 'results/features'
    initial = saved_rows(folder, total, missing, row_bytes)
    queued = missing[:limit]
    print(f'{name}: {initial:,}/{total:,} saved including partial rows; '
          f'GPU batch sizes {args.batch_size}, scheduling {len(queued):,} blocks', flush=True)
    progress = None if args.no_progress else (name, initial, total)
    run_blocks(queued, args.num_gpus, args.state_dir, worker, args, locked=True, progress=progress)
    return queued


def _worker_entry(rank, devices, blocks, worker, args):
    device = devices[rank]
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    assigned = blocks[rank::len(devices)]
    if hasattr(args, 'batch_size'):
        args.rank = rank
        args.gpu_batch = args.batch_size[rank]
        print(f'GPU {device}: selection batch size {args.gpu_batch}', flush=True)
    print(f'GPU {device}: {len(assigned)} blocks assigned, starting at {assigned[0]}', flush=True)
    worker(device, assigned, args)


def run_blocks(indices, num_gpus, state_dir, worker, args, *, locked=False, progress=None):
    """Call worker(device, block_indices, args) once per GPU, with its own local cuda:0."""
    from torch.multiprocessing import spawn

    blocks = list(indices)
    if num_gpus < 1 or len(set(blocks)) != len(blocks) or any(i < 0 for i in blocks):
        raise ValueError('Expected a positive GPU count and unique, nonnegative block IDs.')
    with nullcontext() if locked else state_lock(state_dir):
        if not blocks:
            return
        devices = visible_devices(num_gpus)[:len(blocks)]
        if progress:
            from tqdm import tqdm
            name, initial, total = progress
            # Each process is the only writer of its own counter.
            args.counters = multiprocessing.get_context('spawn').RawArray('q', len(devices))
        group = spawn(_worker_entry, args=(devices, blocks, worker, args),
                      nprocs=len(devices), join=False)
        try:
            if progress:
                with tqdm(total=total, initial=initial, desc=f'{name} scoring', unit='sample',
                          dynamic_ncols=True, mininterval=0.5) as bar:
                    while True:
                        done = group.join(timeout=0.5)
                        bar.update(initial + sum(args.counters) - bar.n)
                        if done:
                            break
            else:
                while not group.join():
                    pass
        finally:
            # Do not release the state lock while any writers from this run remain.
            for process in group.processes:
                if process.is_alive():
                    process.terminate()
            for process in group.processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()

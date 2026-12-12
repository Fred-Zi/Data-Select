"""Run disjoint frozen feature blocks on the GPUs allocated to one Linux node."""

from contextlib import contextmanager, nullcontext
import fcntl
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


def _worker_entry(rank, devices, blocks, worker, args):
    device = devices[rank]
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    assigned = blocks[rank::len(devices)]
    print(f'GPU {device}: {len(assigned)} blocks assigned, starting at {assigned[0]}', flush=True)
    worker(device, assigned, args)


def run_blocks(indices, num_gpus, state_dir, worker, args, *, locked=False):
    """Call worker(device, block_indices, args) once per GPU, with its own local cuda:0."""
    from torch.multiprocessing import spawn

    blocks = list(indices)
    if num_gpus < 1 or len(set(blocks)) != len(blocks) or any(i < 0 for i in blocks):
        raise ValueError('Expected a positive GPU count and unique, nonnegative block IDs.')
    with nullcontext() if locked else state_lock(state_dir):
        if not blocks:
            return
        devices = visible_devices(num_gpus)[:len(blocks)]
        group = spawn(_worker_entry, args=(devices, blocks, worker, args),
                      nprocs=len(devices), join=False)
        try:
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

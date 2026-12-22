"""Run independent Vinci inference batches on one or more local CUDA devices."""
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path

from tqdm import tqdm

if __package__:
    from . import batch_decode, generate as legacy
    from .progress import SCHEDULER_ALIASES, update_progress
else:
    import batch_decode
    import generate as legacy
    from progress import SCHEDULER_ALIASES, update_progress


def plan_batches(rows, limit, batch_size):
    """Keep batch membership stable across device counts, limits and restarts."""
    count = len(rows) if limit is None else min(len(rows), limit)
    for start in range(0, count, batch_size):
        yield rows[start:start + batch_size], rows[start:min(start + batch_size, count)]


def visible_devices(num_gpus):
    import torch

    available = torch.cuda.device_count()
    if available < num_gpus:
        raise ValueError(f'--num-gpus {num_gpus} requested, but only {available} CUDA devices are visible. '
                         'Check the GPU allocation and CUDA_VISIBLE_DEVICES.')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        return [str(index) for index in range(num_gpus)]
    # Preserve scheduler-provided nonconsecutive ordinals, GPU UUIDs and MIG UUIDs.
    return [token.strip() for token in mask.split(',')][:num_gpus]


def _model_identity(base, adapter, batch_size):
    print('Verifying base and adapter weights for reproducible resume.', flush=True)
    protocol = legacy.protocol_signature()
    if batch_size > 1:
        scheduler_sha = legacy._sha(Path(__file__))
        protocol.update(
            backend='transformers+peft, BF16, SDPA, left-padded per-device batches',
            batch_size=batch_size,
            batch_source_sha256=legacy._sha(Path(batch_decode.__file__)),
            scheduling_source_sha256=SCHEDULER_ALIASES.get(scheduler_sha, scheduler_sha),
            batch_rule='consecutive rows of the full split, grouped by effective generation limit',
            sampling_seed_rule='first four bytes of SHA-256 over JSON [split, ordered batch IDs], big endian; '
                               'one-row calls use the single-example seed',
        )
        protocol['singleton_svg_seed_rule'] = protocol.pop('svg_seed_rule')
        protocol['singleton_example_decoding'] = protocol.pop('example_decoding')
    # Size-one runs, including multi-GPU runs, use the published single-example identity.
    return dict(
        base_sha256={p.name: legacy._sha(p) for p in legacy._base_files(base)},
        adapter_sha256={name: legacy._sha(adapter / name)
                        for name in ('adapter_config.json', 'adapter_model.safetensors')},
        protocol=protocol,
    )


@dataclass
class Batch:
    split: str
    rows: list
    pending: dict
    signature: str


def _prepare_split(inputs, out, identity, split, limit, batch_size):
    manifest = inputs / f'{split}.json'
    rows = legacy._rows(manifest, inputs, None)
    target = out / 'predictions' / split
    run = dict(**identity, split=split, input_manifest_sha256=legacy._sha(manifest))
    signature = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    meta = target / '.generation.json'
    if meta.is_file():
        if json.loads(meta.read_bytes()) != json.loads(json.dumps(run)):
            raise ValueError(f'{target}: model, inputs, batch size or decoding protocol changed. '
                             'Select another output directory.')
    elif any(target.glob('*.prediction.json')):
        raise ValueError(f'{target}: existing predictions have no generation metadata.')
    else:
        legacy._atomic_json(meta, run)

    jobs = []
    cached = requested = 0
    for members, wanted in plan_batches(rows, limit, batch_size):
        pending = {}
        for key, _, image in wanted:
            image_hash = legacy._sha(image)
            dest = target / f'{key}.prediction.json'
            if dest.exists():
                old = json.loads(dest.read_bytes())
                if not (old.get('id') == key and old.get('run_signature') == signature
                        and old.get('image_sha256') == image_hash and isinstance(old.get('text'), str)
                        and isinstance(old.get('output_tokens'), int)):
                    raise ValueError(f'{dest}: cached prediction does not match this run.')
                cached += 1
            else:
                pending[key] = image_hash
        requested += len(wanted)
        if pending:
            jobs.append(Batch(split, members, pending, signature))
    print(f'{split}: {cached}/{requested} cached', flush=True)
    return jobs, requested


def _run_worker(rank, devices, assignments, base, adapter, out, batch_size, written):
    # Each spawned process sees only its assigned CUDA device. The existing loader
    # can therefore place the complete base + LoRA on its local cuda:0.
    os.environ['CUDA_VISIBLE_DEVICES'] = devices[rank]
    import torch
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    jobs = assignments[rank]
    label = f'GPU {devices[rank]}'
    processor, model = legacy._load(base, adapter)
    for job in jobs:
        try:
            if batch_size == 1:
                results = [legacy._predict(model, processor, job.split, *job.rows[0])]
            else:
                results = batch_decode.predict_batch(model, processor, job.split, job.rows)
        except torch.OutOfMemoryError as exc:
            raise RuntimeError(f'{label}: CUDA OOM in {job.split}, batch beginning with {job.rows[0][0]}. '
                               'Try a smaller --batch-size with a new --output-dir, or resume this '
                               'directory with the same batch size on a GPU with more free memory.') from exc
        for (key, _, _), result in zip(job.rows, results, strict=True):
            if key in job.pending:
                dest = out / 'predictions' / job.split / f'{key}.prediction.json'
                legacy._atomic_json(dest, dict(id=key, split=job.split, run_signature=job.signature,
                                               image_sha256=job.pending[key], **result))
                written[rank] += 1


def _launch(jobs, devices, base, adapter, out, batch_size, progress):
    from multiprocessing import get_context
    from torch.multiprocessing import spawn

    devices = devices[:len(jobs)]
    assignments = [jobs[i::len(devices)] for i in range(len(devices))]
    for device, assigned in zip(devices, assignments):
        count = sum(len(job.pending) for job in assigned)
        progress.write(f'GPU {device}: loading model for {count} new predictions')
    written = get_context('spawn').RawArray('I', len(devices))
    cached = progress.n
    context = spawn(_run_worker, args=(devices, assignments, base, adapter, out, batch_size, written),
                    nprocs=len(devices), join=False)
    try:
        while not context.join(timeout=0.25):
            update_progress(progress, cached, written)
    finally:
        # Keep the split locks until children are gone, including on Ctrl-C.
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        update_progress(progress, cached, written)


def generate_parallel(base, adapter, inputs, out, splits, limit, *, num_gpus, batch_size):
    if min(num_gpus, batch_size) < 1 or (limit is not None and limit < 1):
        raise ValueError('GPU count, batch size and sample limit must be positive.')
    if not splits or len(set(splits)) != len(splits) or set(splits) - legacy.CAPS.keys():
        raise ValueError(f'Specify distinct splits chosen from {list(legacy.CAPS)}')
    base, adapter, inputs, out = (Path(p).resolve() for p in (base, adapter, inputs, out))
    identity = _model_identity(base, adapter, batch_size)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.model.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model_file = out / 'model.json'
        if model_file.exists():
            if json.loads(model_file.read_bytes()) != json.loads(json.dumps(identity)):
                raise ValueError(f'{out}: model, batch size or decoding protocol changed. '
                                 'Use the same settings to resume, or select a new --output-dir.')
        else:
            legacy._atomic_json(model_file, identity)
    with ExitStack() as locks:
        # Use the same locks as published single-GPU runs. Only the parent schedules writes.
        for split in sorted(splits):
            target = out / 'predictions' / split
            target.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((target / '.generation.lock').open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Another process is generating {split} in {out}') from exc
        jobs = []
        total = 0
        for split in splits:
            split_jobs, requested = _prepare_split(inputs, out, identity, split, limit, batch_size)
            jobs.extend(split_jobs)
            total += requested
        cached = total - sum(len(job.pending) for job in jobs)
        with tqdm(total=total, initial=cached, desc='Generating', unit='sample',
                  dynamic_ncols=True, miniters=1) as progress:
            if jobs:
                _launch(jobs, visible_devices(num_gpus), base, adapter, out, batch_size, progress)
            for job in jobs:
                for key in job.pending:
                    if not (out / 'predictions' / job.split / f'{key}.prediction.json').is_file():
                        raise RuntimeError(f'Missing {job.split}/{key} after worker exit. Rerun to resume.')
    print('All requested predictions are ready.', flush=True)

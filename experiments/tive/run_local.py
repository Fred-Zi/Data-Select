#!/usr/bin/env python3
"""Resume the frozen TIVE selection on one machine with independent GPU workers."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import io
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / 'src'))
from native_rows import NativeRows
from feature_batch import batch_gradients, pending_rows
from local_blocks import add_feature_options, row_saved, run_blocks, run_features, state_lock, validate_batches
from selection_scope import add_scope, selection_root

BLOCK, DIM = 128, 8192
ROW_BYTES = 12 + DIM * 4
# fast_jl 0.1.3 seeds its Rademacher matrix by feature tile. The source
# A100-PCIE-40GB worker used its 108 SMs for the num_feature_tiles argument.
TILES = 108


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sources():
    return read_json(HERE.parent / 'public_sources.json')['sources']


def order_and_plan(root):
    manifest = root / 'manifests'
    plan = read_json(manifest / 'plan.json')
    for name in ('features', 'warm', 'dev'):
        if sha(manifest / (name + '.npy')) != plan['orders'][name]:
            raise ValueError(f'{name}: order differs from the frozen plan')
    if plan['block'] != BLOCK or sha(manifest / 'catalog.sqlite') != plan['catalog_sha256']:
        raise ValueError('Frozen catalog or block size does not match the plan')
    order = np.load(manifest / 'features.npy', mmap_mode='r', allow_pickle=False)
    if len(order) != plan['N'] or plan['K'] != len(order) // 10:
        raise ValueError('Feature pool size or selection budget does not match the frozen plan')
    warm = read_json(root / 'results/warm/done.json')
    if (warm['n'] != plan['warm'] or warm['order'] != plan['orders']['warm']
            or warm['adapter'] != sha(root / 'adapters/warm/adapter_model.safetensors')):
        raise ValueError('Incomplete or mismatched warm adapter')
    if read_json(root / 'configs/run.json') != read_json(HERE / 'configs/run.json'):
        raise ValueError('Unexpected TIVE run configuration')
    return order, plan


def verify_base(root, model):
    lock = root / 'configs/base_lock.json'
    for rec in read_json(lock):
        p = model / rec['path']
        if p.stat().st_size != rec['bytes'] or sha(p) != rec['sha256']:
            raise ValueError(f'{p}: expected weights/processor from {rec["repo"]}@{rec["rev"]}')


def scan(folder, order):
    """Read and CRC-validate historical NPZs; a missing block is schedulable."""
    missing = []
    for index, start in enumerate(range(0, len(order), BLOCK)):
        dst = folder / f'{index:06d}.npz'
        if not dst.exists():
            missing.append(index)
            continue
        expected = order[start:start + BLOCK]
        with np.load(dst, allow_pickle=False) as saved:
            grad, norms = saved['gradient'], saved['norm']
            if (not np.array_equal(saved['ids'], expected) or grad.shape != (len(expected), DIM)
                    or grad.dtype != np.float32 or norms.dtype != np.float32 or norms.shape != (len(expected),)
                    or not np.isfinite(grad).all() or not np.isfinite(norms).all() or (norms < 0).any()):
                raise ValueError(f'{dst}: invalid gradient archive or source IDs')
    return missing


class FeatureModel:
    def __init__(self):
        import fast_jl
        import worker
        self.processor, self.model, self.base = worker.init('features')
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.ptrs = {p.untyped_storage().data_ptr() for p in self.model.parameters()}
        self.project = fast_jl.project_rademacher_8

    def __call__(self, row, blob):
        import worker
        entry = worker.prep(row, blob, self.processor)
        self.model.zero_grad(set_to_none=True)
        with worker.offload(entry, self.ptrs):
            (worker.loss(entry, self.base) / entry[2]).backward()
        return self.project_one(row, [p.grad for p in self.params])

    def batch(self, rows):
        import worker
        entries = [worker.prep(row, blob, self.processor) for row, blob in rows]
        gradients = batch_gradients(entries, self.base, self.model, self.params, self.ptrs,
                                   self.processor.tokenizer.pad_token_id, worker.offload)
        return [self.project_one(row, [g[i] for g in gradients]) for i, (row, _) in enumerate(rows)]

    def project_one(self, row, grads):
        import torch
        flat = torch.cat([g.reshape(-1).float() for g in grads]).unsqueeze(0)
        norm = float(flat.norm())
        vec = self.project(flat.contiguous(), DIM, 0, TILES).float().cpu().numpy()[0]
        if vec.shape != (DIM,) or not np.isfinite(vec).all() or not math.isfinite(norm):
            raise ValueError(f'Invalid gradient for {row["key"]}')
        return norm, vec


class Samples:
    def __init__(self, db, reader):
        self.db, self.reader = db, reader

    def read(self, index):
        loc = self.db.execute('select file,pos,key,task from samples where id=?', (int(index),)).fetchone()
        if loc is None:
            raise ValueError(f'Missing TIVE catalog ID {index}')
        return self.reader.read(*loc)


def calibrate_vinci(model, samples, reference, index, gpu):
    # The archived feature blocks contain only Janus. Establish one persistent
    # Vinci reference under a lock and compare all workers and restarts to it.
    with reference.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not reference.exists():
            norm, vec = model(*samples.read(index))
            if not np.isfinite(vec).all() or not math.isfinite(norm) or norm <= 0 or not np.any(vec):
                raise ValueError('Invalid initial Vinci projection')
            tmp = reference.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.savez(stream, ids=[index], norm=[norm], gradient=vec[None, :])
            tmp.replace(reference)
            print(f'GPU {gpu}: established local Vinci calibration ID {index}', flush=True)
    calibrate(model, samples, reference, gpu, index)


def calibrate(model, samples, reference, gpu, expected_id=None):
    with np.load(reference, allow_pickle=False) as archive:
        index = int(archive['ids'][0])
        if expected_id is not None and index != expected_id:
            raise ValueError('Unexpected calibration sample in Vinci state')
        old = archive['gradient'][0].astype(np.float64)
        old_norm = float(archive['norm'][0])
    norm, vec = model(*samples.read(index))
    scale = max(np.linalg.norm(old), 1e-12)
    relative = np.linalg.norm(vec.astype(np.float64) - old) / scale
    norm_error = abs(norm - old_norm) / max(old_norm, 1e-12)
    print(f'GPU {gpu}: calibration id {index}, projected relative error {relative:.5g}, '
          f'raw norm relative error {norm_error:.5g}', flush=True)
    if not np.isfinite([relative, norm_error]).all() or max(relative, norm_error) > 0.05:
        raise ValueError('Calibration differs by more than 5% from the source GPU; check base, '
                         'warm adapter, BF16 kernels and fast_jl 0.1.3 before mixing gradients')


def extract_block(dst, expected, samples, model, args=None):
    partial = dst.with_suffix('.partial')
    with partial.open('a+b') as file:
        file.seek(0, os.SEEK_END)
        count, tail = divmod(file.tell(), ROW_BYTES)
        if count > len(expected):
            raise ValueError(f'{partial}: too many saved samples')
        if tail:
            file.truncate(count * ROW_BYTES)
        file.seek(0)
        grads, norms = [], []
        for idx in expected[:count]:
            saved_idx, norm = struct.unpack('<Qf', file.read(12))
            vec = np.frombuffer(file.read(DIM * 4), dtype='<f4')
            if idx != saved_idx or not math.isfinite(norm) or not np.isfinite(vec).all():
                raise ValueError(f'{partial}: invalid saved gradient for {idx}')
            grads.append(vec)
            norms.append(norm)
        def single(idx):
            return model(*samples.read(idx))

        def batch(ids):
            return model.batch([samples.read(idx) for idx in ids])

        for idx, (norm, vec) in pending_rows(expected[count:], getattr(args, 'gpu_batch', 1), single, batch):
            file.write(struct.pack('<Qf', idx, norm) + vec.astype('<f4', copy=False).tobytes())
            file.flush()
            row_saved(args)
            grads.append(vec)
            norms.append(norm)
    tmp = dst.with_suffix('.npz.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, ids=expected, gradient=np.stack(grads), norm=np.asarray(norms, dtype=np.float32))
    tmp.replace(dst)
    partial.unlink()


def gpu_worker(device, blocks, args):
    # run_blocks sets CUDA_VISIBLE_DEVICES before importing the model runtime.
    os.environ['TIVE_RUN_ROOT'] = str(args.state_dir)
    os.environ['TIVE_MODEL_DIR'] = str(args.model_dir)
    catalog = args.state_dir / 'manifests/catalog.sqlite'
    db = sqlite3.connect(catalog.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        with NativeRows(args.data_root, sources()) as reader:
            samples = Samples(db, reader)
            if args.stage in ('final', 'dev'):
                import worker
                def items(expected):
                    for idx in expected:
                        yield (int(idx), *samples.read(idx))
                worker.main(args.stage, block_reader=items)
                return
            model = FeatureModel()
            order = np.load(args.output / 'manifests/features.npy', mmap_mode='r')
            if args.source == 'vinci':
                calibrate_vinci(model, samples, args.reference, int(order[0]), device)
            else:
                calibrate(model, samples, args.reference, device)
            if args.stage == 'check':
                return
            for block in blocks:
                expected = order[block * BLOCK:(block + 1) * BLOCK]
                dst = args.output / 'results/features' / f'{block:06d}.npz'
                extract_block(dst, expected, samples, model, args)
                if args.no_progress:
                    print(f'GPU {device}: committed TIVE block {block:06d} ({len(expected)} rows)', flush=True)
    finally:
        db.close()


def select(root, data_root, original):
    import plan
    plan.R, plan.M = root, root / 'manifests'
    catalog = original / 'manifests/catalog.sqlite'
    vinci = original != root
    receipt = plan.M / 'selection.json'
    if receipt.exists():
        old = read_json(receipt)
        if (sha(plan.M / 'final.npy') != old['selection_sha256']
                or sha(root / 'results/instance_scores.npz') != old['scores_sha256']):
            raise ValueError('Existing selection files differ from the final selection receipt')
    else:
        plan.select(catalog, vinci)
    ids = np.load(plan.M / 'final.npy')
    folder = root / 'selection-labels'
    folder.mkdir(exist_ok=True)
    output = folder / 'tive.tsv.gz'
    temp = output.with_suffix('.tmp')
    metadata_path = folder / 'metadata.json'
    if metadata_path.is_file() and output.is_file():
        metadata = read_json(metadata_path)
        if (metadata.get('selection_sha256') == sha(plan.M / 'final.npy')
                and metadata['files'][0]['sha256'] == sha(output)):
            print(f'{len(ids)} selected records already exported: {output}', flush=True)
            return
    counts = Counter()
    source_ids = sources()
    db = sqlite3.connect(catalog.as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        with (NativeRows(data_root, source_ids) as reader, temp.open('wb') as raw,
              gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed,
              io.TextIOWrapper(compressed, encoding='utf-8', newline='') as file):
            table = csv.writer(file, delimiter='\t', lineterminator='\n')
            table.writerow(['selection_rank', 'selected', 'record_key', 'source', 'shard', 'row_index'])
            for rank, idx in enumerate(ids, 1):
                name, pos, key = db.execute('select file,pos,key from samples where dev=0 and id=?', (int(idx),)).fetchone()
                ds, shard, public_pos = reader.coordinate(name, pos, key)
                if vinci and ds != 'vinci':
                    raise ValueError(f'Unexpected source {ds} in Vinci selection')
                counts[ds] += 1
                table.writerow([rank, 1, key.hex(), ds, shard, public_pos])
    finally:
        db.close()
    temp.replace(output)
    write_json(metadata_path, dict(
        selection_sha256=sha(plan.M / 'final.npy'),
        sources={k: dict(repo=repo, revision=rev) for k, (repo, rev) in source_ids.items() if k in counts},
        files=[dict(file=output.name, count=len(ids), selected_by_source=counts, sha256=sha(output))]))
    print(f'Selected {len(ids)} records: {output}', flush=True)


def run(args):
    root = args.state_dir
    with state_lock(root):
        order, _ = order_and_plan(root)
        args.output, order = selection_root(root, 'tive', args.source, order)
        root = args.output
        folder = root / 'results/features'
        folder.mkdir(parents=True, exist_ok=True)
        missing = scan(folder, order)
        total = math.ceil(len(order) / BLOCK)
        remaining = sum(min(BLOCK, len(order) - b * BLOCK) for b in missing)
        print(f'TIVE: {total-len(missing)}/{total} complete blocks, '
              f'{len(order)-remaining}/{len(order)} feature rows', flush=True)
        if args.stage == 'status':
            return
        if args.stage in ('final', 'dev'):
            if missing or not (root / 'manifests/selection.json').is_file():
                raise ValueError('Complete features and select before training the final adapter')
            selection = read_json(root / 'manifests/selection.json')
            if sha(root / 'manifests/final.npy') != selection['selection_sha256']:
                raise ValueError('Final training order differs from the selection receipt')
            if args.stage == 'dev':
                done = read_json(root / 'results/final/done.json')
                if sha(root / 'adapters/final/adapter_model.safetensors') != done['adapter']:
                    raise ValueError('Final adapter differs from the completed training receipt')
            if args.num_gpus != 1:
                raise ValueError('The historical final optimizer and dev runner use --num-gpus 1. '
                                 'Use train_sft.sh with the exported labels for multi-GPU SFT.')
            verify_base(args.state_dir, args.model_dir)
            run_blocks([0], 1, root, gpu_worker, args, locked=True)
            if args.stage == 'dev':
                rows = [r for p in sorted((root / 'results/dev').glob('[0-9]*.json')) for r in read_json(p)]
                if [r['id'] for r in rows] != np.load(root / 'manifests/dev.npy').tolist():
                    raise ValueError('Dev output differs from the 64 frozen IDs')
                tokens = sum(r['tokens'] for r in rows)
                write_json(root / 'results/dev/metrics.json', dict(rows=len(rows), tokens=tokens,
                           nll=sum(r['loss_sum'] for r in rows) / tokens))
            return
        if args.stage == 'select':
            if missing:
                raise ValueError(f'{len(missing)} feature blocks still missing before selection')
        elif missing or args.stage == 'check':
            args.reference = (root / 'results/calibration.npz' if args.source == 'vinci'
                              else next(iter(sorted(folder.glob('[0-9]*.npz'))), None))
            if not args.reference:
                raise ValueError('Restore an original completed NPZ for cross-device calibration')
            verify_base(args.state_dir, args.model_dir)
            if args.stage == 'check':
                run_blocks(list(range(args.num_gpus)), args.num_gpus, root, gpu_worker, args, locked=True)
                return
            queued = run_features('TIVE', missing, args.limit_blocks, len(order), ROW_BYTES, gpu_worker, args)
            if any(not (folder / f'{i:06d}.npz').exists() for i in queued):
                raise RuntimeError('A worker exited before committing its assigned blocks')
            if len(queued) != len(missing):
                print('Reached --limit-blocks; rerun in this directory to continue.')
                return
        if args.stage in ('run', 'select'):
            select(root, args.data_root, args.state_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope(parser)
    add_feature_options(parser)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--limit-blocks', '--max-blocks', type=int, help='Process at most N new feature blocks')
    parser.add_argument('--stage', choices=('run', 'status', 'check', 'features', 'select', 'final', 'dev'), default='run')
    parser.add_argument('--status', dest='stage', action='store_const', const='status',
                        help='Alias for --stage status')
    args = parser.parse_args()
    validate_batches(parser, args)
    if not __debug__:
        parser.error('Run without Python -O to retain selection consistency checks.')
    if args.source == 'vinci' and args.stage in ('final', 'dev'):
        parser.error('Use scripts/train_sft.sh with Vinci labels. Historical final/dev require --source all.')
    if args.num_gpus < 1 or (args.limit_blocks is not None and args.limit_blocks < 1):
        parser.error('GPU count and block limit must be positive')
    if args.stage not in ('select', 'status') and args.data_root is None:
        parser.error('--data-root is required')
    if args.stage not in ('select', 'status') and args.model_dir is None:
        parser.error('--model-dir is required')
    for name in ('data_root', 'state_dir', 'model_dir'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    run(args)


if __name__ == '__main__':
    main()

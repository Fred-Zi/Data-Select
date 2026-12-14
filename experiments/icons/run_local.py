#!/usr/bin/env python3
"""Continue the frozen ICONS run from its committed 128-example score blocks."""
import argparse
from contextlib import closing
import csv
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
sys.path.insert(0, str(HERE.parent))
from plan import B, hashfile, save, select
from feature_batch import batch_gradients, pending_rows
from local_blocks import add_feature_options, row_saved, run_blocks, run_features, state_lock, validate_batches
from selection_scope import add_scope, reference_positions, selection_root

DOMAINS = ('chart', 'web', 'svg', 'plot', 'chem')
# Same layout as the historical worker's <Qf + 5 * float32 partial-row journal.
ROW = np.dtype([('id', '<u8'), ('norm', '<f4'), ('values', '<f4', (len(DOMAINS),))])


def require(check, message):
    if not check:
        raise ValueError(message)


def check_files(root, locks):
    for name, expected in locks.items():
        path = root / name
        require(path.is_file() and hashfile(path) == expected, f'Frozen file missing or changed: {path}')


def valid_scores(values, norms, count):
    return (values.shape == (count, len(DOMAINS)) and norms.shape == (count,)
            and np.isfinite(values).all() and np.isfinite(norms).all() and (norms > 0).all())


def block_ids(order, block):
    return order[block * B:(block + 1) * B]


def scan(root, order):
    folder = root / 'results/features'
    total = math.ceil(len(order) / B)
    present = set()
    count = 0
    for path in folder.glob('*.npz'):
        stem = path.stem
        require(stem.isascii() and stem.isdigit() and stem == f'{int(stem):06d}' and int(stem) < total,
                f'Unexpected score block: {path}')
        block = int(stem)
        expected = block_ids(order, block)
        with np.load(path, allow_pickle=False) as data:
            require(np.array_equal(data['ids'], expected) and valid_scores(data['values'], data['norm'], len(expected)),
                    f'Invalid IDs, scores or norms in {path}')
        present.add(block)
        count += len(expected)
    print(f'ICONS: {count:,}/{len(order):,} scores, {len(present):,}/{total:,} complete blocks', flush=True)
    return [i for i in range(total) if i not in present]


def score_block(path, ids, compute, batch=None, args=None):
    """Append each finished row, then publish the standard block via atomic rename."""
    partial = path.with_suffix('.partial')
    with partial.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        count, tail = divmod(stream.tell(), ROW.itemsize)
        require(count <= len(ids), f'Overlong partial block: {partial}')
        if tail:
            stream.truncate(count * ROW.itemsize)
        stream.seek(0)
        prefix = np.fromfile(stream, dtype=ROW, count=count)
        require(np.array_equal(prefix['id'], ids[:count]) and valid_scores(prefix['values'], prefix['norm'], count),
                f'Invalid partial block: {partial}')
        stream.seek(0, os.SEEK_END)
        for item, (scores, norm) in pending_rows(ids[count:], getattr(args, 'gpu_batch', 1), compute, batch):
            require(valid_scores(scores[None, :], np.array([norm]), 1), f'Nonfinite score or norm for {item}')
            stream.write(np.array([(item, norm, scores)], dtype=ROW).tobytes())
            stream.flush()
            os.fsync(stream.fileno())
            row_saved(args)
        stream.seek(0)
        rows = np.fromfile(stream, dtype=ROW)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as output:
        np.savez(output, ids=ids, values=rows['values'], norm=rows['norm'])
        output.flush()
        os.fsync(output.fileno())
    tmp.replace(path)
    partial.unlink()


def use_local_references(output):
    """Choose the basis under the parent state lock, before spawning any workers."""
    cache = output / 'manifests/vinci_references.npz'
    folder = output / 'results/features'
    receipt = folder / 'reference.json'
    if receipt.exists():
        require(cache.is_file() and json.loads(receipt.read_bytes()) == {'sha256': hashfile(cache)},
                f'ICONS reference missing or changed: {cache}. Restore it before resuming.')
        return True
    # Earlier versions used the archived A100 vectors even in Vinci-only runs.
    if any(folder.glob('*.npz')) or any(p.stat().st_size for p in folder.glob('*.partial')):
        require(not cache.exists(), 'Unbound ICONS references alongside existing scores. Restore reference.json.')
        print('ICONS: resuming legacy Vinci scores with the original A100 references', flush=True)
        return False
    return True


def local_references(output, ids, project, device):
    """One worker builds the Vinci basis. All devices and restarts share its exact bytes."""
    cache = output / 'manifests/vinci_references.npz'
    folder = output / 'results/features'
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'reference.json'
    with cache.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            require(not receipt.exists(), f'Missing ICONS references: {cache}')
            rows = []
            print(f'GPU {device}: building {len(ids)} local Vinci reference gradients', flush=True)
            for i, item in enumerate(ids, 1):
                rows.append(project(int(item)))
                if i % 10 == 0 or i == len(ids):
                    print(f'GPU {device}: Vinci references {i}/{len(ids)}', flush=True)
            vectors = np.stack(rows)
            validate_vectors(vectors, len(ids))
            tmp = cache.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.savez(stream, ids=ids, vectors=vectors)
            tmp.replace(cache)
        with np.load(cache, allow_pickle=False) as data:
            require(np.array_equal(data['ids'], ids), 'Unexpected Vinci reference IDs or order')
            vectors = data['vectors']
            validate_vectors(vectors, len(ids))
        identity = {'sha256': hashfile(cache)}
        if receipt.exists():
            require(json.loads(receipt.read_bytes()) == identity, f'Changed ICONS references: {cache}')
        else:
            save(receipt, identity)
        return vectors


def validate_vectors(vectors, count):
    require(vectors.shape == (count, 5120) and vectors.dtype == np.float32
            and np.allclose(np.linalg.norm(vectors, axis=1), 1., rtol=1e-5),
            'Invalid local ICONS reference vectors')


def gpu_worker(device, blocks, args):
    # local_blocks binds this process to one physical CUDA device before importing torch.
    os.environ['ICONS_RUN_ROOT'] = str(args.state_dir)
    import torch
    from trak.projectors import CudaProjector, ProjectionType
    import worker
    from native_rows import NativeRows

    root = args.state_dir
    manifests = root / 'manifests'
    order = np.load(args.output / 'manifests/features.npy', mmap_mode='r')
    reference_ids = np.load(manifests / 'reference.npy')
    refs = torch.from_numpy(np.load(manifests / 'reference_vectors.npy')).to('cuda')
    with closing(sqlite3.connect((manifests / 'design.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        groups = reference_positions(db, reference_ids, args.source)
    vectors = refs.reshape(-1, 5120)
    print(f'GPU {device}: reference counts {[len(group) for group in groups]}', flush=True)
    processor, model, base = worker.init('features', args.model_dir)
    params = [param for param in model.parameters() if param.requires_grad]
    ptrs = {param.untyped_storage().data_ptr() for param in model.parameters()}
    dimension = sum(p.numel() for p in params)
    require(dimension == 43_646_976, f'Unexpected trainable dimension: {dimension}')
    projector = CudaProjector(grad_dim=dimension, proj_dim=5120, seed=0, proj_type=ProjectionType.rademacher,
                              device=torch.device('cuda:0'), max_batch_size=16)
    # fast_jl accepts the SM count as its last argument. Reuse the original full A100 PCIe 40 GB launch geometry.
    projector.num_sms = 108
    sources = json.loads((manifests / 'pool.json').read_bytes())['sources']
    with closing(sqlite3.connect((manifests / 'design.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True)) as db, \
         NativeRows(args.data_root, sources) as reader:
        def prepare(item):
            coords = db.execute('SELECT file,pos,key,task FROM samples WHERE id=?', (item,)).fetchone()
            require(coords is not None, f'Missing frozen ID: {item}')
            row, blob = reader.read(*coords)
            return worker.prep(row, blob, processor)

        def projected(item):
            entry = prepare(item)
            model.zero_grad(set_to_none=True)
            with worker.offload(entry, ptrs):
                (worker.loss(entry, base) / entry[2]).backward()
            return project_one(item, [p.grad for p in params])

        def project_one(item, grads):
            flat = torch.cat([g.detach().flatten().to(torch.float16) for g in grads]).unsqueeze(0)
            norm = float(torch.linalg.vector_norm(flat, dtype=torch.float32))
            raw = projector.project(flat, model_id=0).float().flatten()
            length = raw.norm()
            require(math.isfinite(norm) and norm > 0 and torch.isfinite(length).item() and length.item() > 0,
                    f'Invalid gradient projection for ID {item}')
            return raw / length, norm

        if args.local_references:
            positions = [pos for group in groups for pos in group]
            local = local_references(args.output, reference_ids[positions],
                                     lambda item: projected(item)[0].cpu().numpy(), device)
            vectors[positions] = torch.from_numpy(local).to(vectors.device)
        by_domain = [vectors[group] for group in groups]
        if args.source == 'vinci':
            means = torch.stack([group.mean(dim=0) for group in by_domain])
        else:
            means = torch.from_numpy(np.load(manifests / 'reference_means.npy')).to('cuda')

        # Recompute independent probes even on the GPU that built the reference cache.
        basis = 'local Vinci' if args.local_references else 'archived A100'
        for position in (groups[0][0], groups[-1][0]):
            unit, _ = projected(int(reference_ids[position]))
            expected = torch.stack([(group @ unit).mean() for group in by_domain])
            torch.testing.assert_close(means @ unit, expected, rtol=2e-4, atol=5e-6)
            cosine = torch.nn.functional.cosine_similarity(unit, vectors[position], dim=0).item()
            require(cosine >= 0.995, f'GPU {device}: {basis} reference {position} cosine {cosine:.6f} < 0.995; '
                                    'check model, inputs, fast_jl and CUDA environment before resuming')
            print(f'GPU {device}: {basis} reference {position} cosine {cosine:.6f}', flush=True)

        if args.stage == "check":
            return

        def compute(item):
            unit, norm = projected(item)
            return (means @ unit).cpu().numpy(), norm

        def batch(items):
            entries = [prepare(item) for item in items]
            gradients = batch_gradients(entries, base, model, params, ptrs,
                                        processor.tokenizer.pad_token_id, worker.offload)
            results = []
            for i, item in enumerate(items):
                unit, norm = project_one(item, [g[i] for g in gradients])
                results.append(((means @ unit).cpu().numpy(), norm))
            return results

        for index, block in enumerate(blocks, 1):
            dest = args.output / 'results/features' / f'{block:06d}.npz'
            score_block(dest, block_ids(order, block), compute, batch, args)
            if args.no_progress:
                print(f'GPU {device}: {index}/{len(blocks)} new blocks, saved {dest.name}', flush=True)


def export_labels(root, original):
    """Attach the frozen public coordinates to the voted rankings."""
    manifest = root / 'manifests'
    receipt = json.loads((manifest / 'selection.json').read_bytes())
    key_path = manifest / 'selected_ids.tsv.gz'
    require(receipt['ids_sha256'] == hashfile(key_path), 'Unexpected ranked selection digest')
    with gzip.open(key_path, 'rt') as stream:
        keys = [row['record_key'] for row in csv.DictReader(stream, delimiter='\t')]
    require(len(keys) == len(set(keys)) == receipt['K'], 'Unexpected selected count or duplicate keys')
    chosen = dict.fromkeys(keys)
    frozen = original / 'manifests'
    sources = json.loads((frozen / 'pool.json').read_bytes())['sources']
    if original != root:
        sources = {'vinci': sources['vinci']}
    with gzip.open(frozen / 'matched_public_rows.tsv.gz', 'rt') as stream:
        for record in csv.DictReader(stream, delimiter='\t'):
            key = record['record_key']
            if key in chosen:
                pool, shard, row = record['pool'], record['public_shard'], int(record['zero_based_row'])
                canonical = json.dumps(sources[pool] + [shard, row], separators=(',', ':')).encode()
                require(chosen[key] is None and record['stage'] == 'train' and hashlib.sha256(canonical).hexdigest() == key,
                        f'Invalid public mapping: {key}')
                chosen[key] = (pool, shard, row)
    require(all(chosen.values()), 'Some selected rows lack pinned public coordinates')
    folder = root / 'selection-labels'
    folder.mkdir(exist_ok=True)
    path = folder / 'icons.tsv.gz'
    temp = folder / 'icons.tsv.gz.tmp'
    with temp.open('wb') as blob, gzip.GzipFile(filename='', mode='wb', fileobj=blob, mtime=0) as zipped, \
         io.TextIOWrapper(zipped, encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(('selection_rank', 'selected', 'record_key', 'source', 'shard', 'row_index'))
        for rank, (key, coordinate) in enumerate(chosen.items(), 1):
            writer.writerow((rank, 1, key, *coordinate))
    temp.replace(path)
    save(folder / 'metadata.json', {
        'sources': {pool: {'repo': repo, 'revision': rev} for pool, (repo, rev) in sources.items()},
        'files': {path.name: {'count': len(keys), 'sha256': hashfile(path)}},
    })
    print(f'ICONS selected {len(keys):,} samples: {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope(parser)
    add_feature_options(parser)
    parser.add_argument('--state-dir', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, help='VinciCoder Parquet directory, HF cache or dataset parent')
    parser.add_argument('--model-dir', type=Path, help='Offline copy of the locked Qwen3-VL-8B-Instruct checkpoint')
    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--max-blocks', '--limit-blocks', type=int, help='Compute at most this many new blocks in total for a trial')
    parser.add_argument('--stage', choices=('run', 'status', 'check', 'features', 'select', 'final', 'dev'), default='run')
    parser.add_argument('--status', dest='stage', action='store_const', const='status',
                        help='Validate the migrated state and count complete blocks on CPU')
    args = parser.parse_args()
    validate_batches(parser, args)
    if args.source == 'vinci' and args.stage in ('final', 'dev'):
        parser.error('Use scripts/train_sft.sh with Vinci labels. Historical final/dev require --source all.')
    if not __debug__:
        parser.error('Run without Python -O so the historical worker checks remain enabled.')
    if args.num_gpus < 1 or (args.max_blocks is not None and args.max_blocks < 1):
        parser.error('GPU count and max blocks must be positive')
    args.state_dir = args.state_dir.resolve()
    root = args.state_dir
    check_files(root, json.loads((HERE / 'configs/resume_hashes.json').read_bytes()))
    order = np.load(root / 'manifests/features.npy', mmap_mode='r')
    with state_lock(root):
        args.output, order = selection_root(root, 'icons', args.source, order)
        args.local_references = args.source == 'vinci' and use_local_references(args.output)
        missing = scan(args.output, order)
        if args.stage == 'status':
            return
        if args.stage == 'select' and missing:
            raise ValueError(f'{len(missing)} complete feature blocks still needed before selection')
        if args.stage in ('final', 'dev') and (missing or not (root / 'manifests/selection.json').is_file()):
            raise ValueError('Complete feature scoring and global selection before final training or dev')
        if args.stage in ('final', 'dev') and args.num_gpus != 1:
            parser.error('Historical final SFT and dev use --num-gpus 1; use train_sft.sh with the labels for DDP SFT.')
        if missing or args.stage in ('check', 'final', 'dev'):
            if not args.data_root or not args.model_dir:
                parser.error('Provide --data-root and --model-dir to run the requested GPU stage.')
            args.data_root, args.model_dir = args.data_root.resolve(), args.model_dir.resolve()
            model_lock = json.loads((root / 'configs/base_lock.json').read_bytes())
            check_files(args.model_dir, {r['path']: r['sha256'] for r in model_lock})
        if args.stage in ('final', 'dev'):
            import historical_sft as sft
            final_order = sft.train_order(root)
            if args.stage == 'final':
                run_blocks([0], 1, root, sft.run_worker, args, locked=True)
                print(sft.verify_training(root, final_order), flush=True)
                return
            training = sft.verify_training(root, final_order)
            dev_file = root / 'manifests/dev.npy'
            dev_sha = hashfile(dev_file)
            require(dev_sha == json.loads((root/'manifests/plan.json').read_bytes())['orders']['dev'],
                    'Independent dev order differs from the frozen plan')
            base_identity = dict(base_lock_sha256=hashfile(root/'configs/base_lock.json'), dev_sha256=dev_sha)
            sft.bind_dev(root, 'dev_base', base_identity)
            sft.bind_dev(root, 'dev', dict(**base_identity, adapter_sha256=training['adapter_sha256']))
            run_blocks([0], 1, root, sft.run_worker, args, locked=True)
            print(sft.evaluate_dev(root, np.load(dev_file), training), flush=True)
            return
        if args.stage == 'check':
            run_blocks(list(range(args.num_gpus)), args.num_gpus, root, gpu_worker, args, locked=True)
            return
        if missing:
            (args.output / 'results/features').mkdir(exist_ok=True, parents=True)
            run_features('ICONS', missing, args.max_blocks, len(order), ROW.itemsize, gpu_worker, args)
            if scan(args.output, order):
                print('Partial feature run complete; rerun the same command to continue.', flush=True)
                return
        if args.stage in ('run', 'select'):
            select(args.output, root)
            export_labels(args.output, root)


if __name__ == '__main__':
    main()

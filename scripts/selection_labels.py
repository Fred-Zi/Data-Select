"""Expand finished migration/tive-icons scores into nested Vinci training sets."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from prepare_subset import ROOT, SHARDS, read_manifest, sha256

BUDGET = 1_505_863
CUTS = (150586, 301173, 451759)
SOURCE = dict(repo='DocTron-Hub/VinciCoder-1.6M-SFT', revision='974a038fb6f695e7a935112d4df430926fc468b3')
# Public row coordinates of the frozen training IDs, checked against migration/tive-icons a8a9354.
POOLS = {
    'tive': (1505863, 150586, '74fef45cd6423a06e0ef3d2f5890bbe2ab174297ddaccb040ab82b7aa12f1256'),
    'icons': (1321593, 132159, 'a013f7e32429d2afd29cc821a345910226592499ed2d947b7a5e06ca95df2d5c'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_map(method):
    path = ROOT / 'assets' / f'{method}.npz'
    require(sha256(path) == POOLS[method][2], f'Unexpected candidate map {path}')
    with np.load(path, allow_pickle=False) as data:
        return data['ids'], data['names'].tolist(), data['shard'], data['row']


def record_keys(names, shard, row):
    # Same SHA-256 as prepare_subset.index_labels, with a precomputed prefix per shard.
    prefix = [json.dumps([SOURCE['repo'], SOURCE['revision'], name], separators=(',', ':'))[:-1].encode() + b','
              for name in names]
    return np.fromiter((hashlib.sha256(prefix[s] + str(int(r)).encode() + b']').hexdigest()
                        for s, r in zip(shard, row, strict=True)), dtype='S64', count=len(row))


def quota(counts, weights, target):
    """Capped largest-remainder allocation from migration/tive-icons, TIVE plan.py."""
    weights = np.asarray(weights, dtype=float)
    require(0 <= target <= counts.sum() and weights.shape == counts.shape
            and np.isfinite(weights).all() and (weights >= 0).all(), 'Invalid TIVE quota inputs')
    alloc = np.zeros_like(counts)
    while target:
        active = np.flatnonzero(alloc < counts)
        w = weights[active]
        if not w.sum():
            w = np.ones(len(active))
        shares = target * w / w.sum()
        capacity = counts[active] - alloc[active]
        full = shares >= capacity
        if full.any():
            alloc[active[full]] += capacity[full]
            target -= int(capacity[full].sum())
            continue
        whole = np.floor(shares).astype(int)
        alloc[active] += whole
        target -= int(whole.sum())
        alloc[active[np.argsort(-(shares-whole), kind='stable')[:target]]] += 1
        break
    return alloc


def tive_order(ids, names, shard, scores, receipt, final, cuts=CUTS):
    """Keep the original randomized draw. Sample successive increments from survivors."""
    tasks = ['vinci/' + Path(name).stem for name in names]
    require(receipt['tasks'] == tasks, 'TIVE task order changed')
    influence = scores['influence']
    norms = scores['gradient_norm']
    require(influence.shape == norms.shape == ids.shape and np.isfinite(influence).all()
            and np.isfinite(norms).all() and (norms >= 0).all(), 'Invalid TIVE score vector')
    counts = np.bincount(shard, minlength=len(tasks))
    weights = np.array(receipt['task_mean_gradient_norm'])
    means = np.bincount(shard, weights=norms, minlength=len(tasks)) / counts
    require(np.allclose(means, weights, rtol=2e-6, atol=1e-12), 'Gradient norms differ from TIVE receipt')
    first = np.searchsorted(ids, final)
    require(len(first) == cuts[0] and (first < len(ids)).all() and np.array_equal(ids[first], final)
            and len(np.unique(first)) == len(first), 'Invalid TIVE first selection')
    previous = np.bincount(shard[first], minlength=len(tasks))
    require(np.array_equal(previous, receipt['allocation']) and
            np.array_equal(previous, quota(counts, weights, cuts[0])), 'TIVE first-stage quota mismatch')
    bands = [first]
    levels = [dict(zip(tasks, previous.tolist()))]
    live = np.ones(len(ids), dtype=bool)
    live[first] = False
    for stage, target in enumerate(cuts[1:], 2):
        alloc = quota(counts, weights, target)
        if (alloc < previous).any():
            # Rounding can make a task lose a seat. Never remove a previous training row.
            alloc = previous + quota(counts - previous, weights, target - int(previous.sum()))
        rng = np.random.default_rng([42, stage])
        added = []
        for task, number in enumerate(alloc - previous):
            if not number:
                continue
            group = np.flatnonzero(live & (shard == task))
            logits = .001 * influence[group].astype(np.float64)
            p = np.exp(logits - logits.max())
            added.append(rng.choice(group, int(number), replace=False, p=p/p.sum()))
        block = np.concatenate(added)
        live[block] = False
        bands.append(block)
        levels.append(dict(zip(tasks, alloc.tolist())))
        previous = alloc
    return np.concatenate(bands), dict(task_quotas=levels, selection='TIVE nested draws, seed [42, stage]')


def icons_order(ids, keys, scores, receipt, final, cuts=CUTS):
    """Extend the original five-domain vote order, preserving lexicographic ID ties."""
    values = scores['scores']
    require(values.shape == (len(ids), 5) and np.isfinite(values).all()
            and np.array_equal(scores['keys'], keys), 'Invalid ICONS scores or coordinate keys')
    threshold = np.percentile(values, 90, axis=0)
    votes = (values >= threshold).sum(axis=1)
    require(np.array_equal(votes, scores['votes']) and np.allclose(threshold, receipt['thresholds'])
            and np.array_equal(np.bincount(votes, minlength=6), receipt['votes_histogram']),
            'ICONS votes do not match the stored selection')
    order = np.lexsort((keys, -votes))
    expected = ids[order[:len(final)]].copy()
    np.random.default_rng(42).shuffle(expected)
    require(np.array_equal(expected, final), 'ICONS prefix differs from migration/tive-icons final.npy')
    return order[:cuts[-1]], dict(selection='ICONS votes descending, record_key ascending',
                                  thresholds=threshold.tolist(), votes_histogram=receipt['votes_histogram'])


def write_labels(dest, meta, rank, keys, names, shard, row):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.labels-') as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        file = stage / 'vinci.tsv.gz'
        with file.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0,
                                                    compresslevel=4) as z, io.TextIOWrapper(z, encoding='utf8') as f:
            table = csv.writer(f, delimiter='\t', lineterminator='\n')
            table.writerow(['selection_rank', 'band_end_percent', 'source', 'shard', 'row_index', 'record_key'])
            for i, j in enumerate(rank, 1):
                pct = 10 if i <= CUTS[0] else 20 if i <= CUTS[1] else 30
                table.writerow((i, pct, 'vinci', names[shard[j]], row[j], keys[j].decode()))
        meta['files'] = {file.name: dict(count=len(rank), sha256=sha256(file))}
        (stage / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        read_manifest(file)
        stage.rename(dest)


def export(method, state, dest):
    n, k, map_digest = POOLS[method]
    root = state / 'vinci' if (state / 'vinci').is_dir() else state
    manifest = root / 'manifests'
    path = root / 'results' / ('scores.npz' if method == 'icons' else 'instance_scores.npz')
    for f in (path, manifest / 'plan.json', manifest / 'selection.json', manifest / 'final.npy'):
        if not f.is_file():
            raise FileNotFoundError(f'Missing {f}. Point --state-dir at the completed Vinci selection. '
                                    'The original 10% TSV alone cannot supply 30%.')
    plan, receipt = [json.loads((manifest / name).read_bytes()) for name in ('plan.json', 'selection.json')]
    require((plan['method'], plan['source'], plan['N'], plan['K']) == (method, 'vinci', n, k)
            and (receipt['N'], receipt['K']) == (n, k), f'Wrong {method} Vinci selection plan or receipt')
    fingerprint = dict(scores=sha256(path), receipt=sha256(manifest / 'selection.json'),
                       final=sha256(manifest / 'final.npy'), coordinates=map_digest, version=1)
    require(fingerprint['final'] == receipt['selection_sha256' if method == 'tive' else 'order_sha256'],
            'final.npy digest differs from selection receipt')
    if method == 'tive':
        require(fingerprint['scores'] == receipt['scores_sha256'], 'TIVE scores digest mismatch')
    if (dest / 'metadata.json').is_file():
        meta = json.loads((dest / 'metadata.json').read_bytes())
        require(meta['method'] == method and meta['origin'] == fingerprint and meta['cumulative'] == list(CUTS),
                f'Existing labels in {dest} are for a different selection. Use a fresh directory.')
        read_manifest(dest / 'vinci.tsv.gz')
        print(f'Reusing verified {method} labels in {dest}')
        return
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f'Use an empty label output directory: {dest}')
    ids, names, shard, row = load_map(method)
    require(names == sorted(SHARDS) and len(ids) == n, 'Unexpected training pool')
    final = np.load(manifest / 'final.npy', allow_pickle=False)
    require(final.shape == (k,) and final.dtype.kind in 'iu', 'Unexpected migration selection size or type')
    print(f'{method}: checking {n:,} Vinci scores and original {k:,} selections', flush=True)
    with np.load(path, allow_pickle=False) as scores:
        require(np.array_equal(scores['ids'], ids), 'Score IDs differ from the frozen Vinci candidate order')
        keys = record_keys(names, shard, row)
        if method == 'icons':
            rank, extra = icons_order(ids, keys, scores, receipt, final)
        else:
            rank, extra = tive_order(ids, names, shard, scores, receipt, final)
    require(len(rank) == len(np.unique(rank)) == CUTS[-1], 'Wrong size or duplicate training records')
    meta = dict(method=method, population=n, budget_population=BUDGET, cumulative=list(CUTS),
                original_count=k, origin=fingerprint, sources=dict(vinci=SOURCE), **extra)
    write_labels(dest, meta, rank, keys, names, shard, row)
    print(f'{method}: {CUTS} unique cumulative records in {dest}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=POOLS, required=True)
    p.add_argument('--state-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    try:
        export(args.method, args.state_dir or Path('work/selection') / args.method,
               args.output_dir or Path('work/vinci30-labels') / args.method)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f'Selection import failed: {exc}') from None

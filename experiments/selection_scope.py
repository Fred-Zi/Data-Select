"""Keep the derived Vinci candidate order and results separate from the archived run."""
from contextlib import closing
import json
import sqlite3

import numpy as np


def add_scope(parser):
    parser.add_argument('--source', choices=('vinci', 'all'), default='vinci',
                        help='Score only VinciCoder (default), or replay the historical mixed pool.')


def selection_root(root, method, source, order):
    """Called under state_lock, after verification of the original order and catalog."""
    if source == 'all':
        return root, order
    if method == 'tive':
        name, predicate = 'catalog.sqlite', 'dev=0'
    elif method == 'icons':
        name, predicate = 'design.sqlite', "stage='train'"
    else:
        raise ValueError(f'Unknown method {method}')
    original = root / 'manifests'
    uri = (original / name).as_uri() + '?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(f"SELECT id FROM samples WHERE {predicate} AND file GLOB 'vinci_*' ORDER BY id")
        ids = np.fromiter((r[0] for r in rows), dtype=order.dtype)
    positions = np.searchsorted(order, ids)
    if (not len(ids) or not np.all(order[1:] > order[:-1]) or positions[-1] >= len(order)
            or not np.array_equal(order[positions], ids)):
        raise ValueError('Vinci candidate IDs are missing from the frozen order')
    # TIVE floors the budget. ICONS rounds to the nearest sample.
    budget = (len(ids) + (5 if method == 'icons' else 0)) // 10
    out = root / 'vinci'
    folder = out / 'manifests'
    folder.mkdir(parents=True, exist_ok=True)
    plan = dict(method=method, source='vinci', N=len(ids), K=budget, block=128,
                warm_adapter='original mixed pool')
    for path, value in [(folder / 'features.npy', ids), (folder / 'plan.json', plan)]:
        if path.exists():
            if path.suffix == '.npy':
                matches = np.array_equal(np.load(path, allow_pickle=False), value)
            else:
                matches = json.loads(path.read_bytes()) == value
            if not matches:
                raise ValueError(f'{path}: unexpected Vinci plan or feature IDs')
        else:
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                if path.suffix == '.npy':
                    np.save(stream, value)
                else:
                    stream.write(json.dumps(value, indent=2).encode())
            tmp.replace(path)
    print(f'{method}: VinciCoder only, N={len(ids):,}, K={budget:,}, output={out}', flush=True)
    return out, ids


def reference_positions(db, ids, source):
    """Indices into each of the five frozen reference groups, in original order."""
    groups = []
    for start in range(0, len(ids), 32):
        positions = []
        for pos in range(start, start + 32):
            row = db.execute('SELECT file FROM samples WHERE id=?', (int(ids[pos]),)).fetchone()
            if not row:
                raise ValueError(f'Missing reference ID {ids[pos]}')
            if source == 'all' or row[0].startswith('vinci_'):
                positions.append(pos)
        if not positions:
            raise ValueError(f'No {source} reference for group {len(groups)}')
        groups.append(positions)
    return groups

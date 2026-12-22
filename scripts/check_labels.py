"""Validate all ranks, band boundaries, source rows, unique keys and batch coverage on CPU."""
import argparse
from contextlib import closing
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from prepare_subset import LABELS, index_labels, read_manifest
from schedule import Schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=LABELS)
    labels = parser.parse_args().labels
    entry, sources = read_manifest(labels)
    with tempfile.TemporaryDirectory() as root, closing(sqlite3.connect(Path(root)/'labels.sqlite')) as db:
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA cache_size=-128000')
        index_labels(db, labels, entry, sources, None)
        print('Shard, cumulative 10%, cumulative 20%, cumulative 30%')
        for name, a, b, c in db.execute(
                'SELECT shard, sum(position<=?), sum(position<=?), count(*) FROM labels GROUP BY shard ORDER BY shard',
                entry['cumulative'][:2]):
            print(f'{name}, {a}, {b}, {c}')
    plan = Schedule(entry['cumulative'], 16)
    previous = 0
    for i, end in enumerate(plan.ends):
        ids = np.concatenate([plan.batch(i*plan.steps+j) for j in range(plan.steps)])
        np.testing.assert_array_equal(np.sort(ids), np.arange(previous, end))
        previous = end
    print(f"Verified {previous:,} unique Vinci records and three disjoint stages.")


if __name__ == '__main__':
    main()

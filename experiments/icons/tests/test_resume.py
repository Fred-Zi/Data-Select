"""CPU regression tests for migrated ICONS blocks, voting and public labels."""
from contextlib import closing
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_local as icons


class ResumeTest(unittest.TestCase):
    def test_partial_legacy_rows_are_not_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / '000000.npz'
            ids = np.array([7, 11, 25], dtype=np.int64)
            values = np.arange(5, dtype=np.float32)
            with out.with_suffix('.partial').open('wb') as stream:
                stream.write(np.array([(7, 2, values)], dtype=icons.ROW).tobytes())
                stream.write(b'torn')
            computed = []

            def score(item):
                computed.append(item)
                return values + item, float(item)

            icons.score_block(out, ids, score)
            self.assertEqual(computed, [11, 25])
            self.assertFalse(out.with_suffix('.partial').exists())
            with np.load(out) as result:
                np.testing.assert_equal(result['ids'], ids)
                np.testing.assert_equal(result['values'][0], values)
                np.testing.assert_equal(result['norm'], [2, 11, 25])

    def test_complete_votes_export_ranked_pinned_public_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, features = root / 'manifests', root / 'results/features'
            manifest.mkdir()
            features.mkdir(parents=True)
            sources = {'janus': ['QiushiSun/JanusCode-800K', 'a' * 40],
                       'vinci': ['DocTron-Hub/VinciCoder-1.6M-SFT', 'b' * 40]}
            (manifest / 'pool.json').write_text(json.dumps({'sources': sources}))
            (manifest / 'plan.json').write_text(json.dumps({'N': 5, 'K': 2}))
            ids = np.arange(5, dtype=np.int64)
            np.save(manifest / 'features.npy', ids)
            table = []
            with closing(sqlite3.connect(manifest / 'design.sqlite')) as db, db:
                db.execute('CREATE TABLE samples(id INTEGER, key BLOB, stage TEXT)')
                for i in range(5):
                    pool = 'janus' if i < 2 else 'vinci'
                    shard = f'{pool}.parquet'
                    key = hashlib.sha256(json.dumps([*sources[pool], shard, i], separators=(',', ':')).encode()).digest()
                    db.execute('INSERT INTO samples VALUES(?,?,?)', (i, key, 'train'))
                    table.append((key.hex(), pool, shard, i, 'train'))
            with gzip.open(manifest / 'matched_public_rows.tsv.gz', 'wt') as stream:
                writer = csv.writer(stream, delimiter='\t')
                writer.writerow(('record_key', 'pool', 'public_shard', 'zero_based_row', 'stage'))
                writer.writerows(table)
            out = features / '000000.npz'
            np.savez(out, ids=ids, values=np.array([[4,4,4,0,0],[0,0,0,3,3]] + [[0]*5]*3, dtype=np.float32),
                     norm=np.ones(5, dtype=np.float32))
            self.assertEqual(icons.scan(root, ids), [])
            icons.select(root)
            icons.export_labels(root, root)
            directory = root / 'selection-labels'
            with gzip.open(directory / 'icons.tsv.gz', 'rt') as stream:
                selected = list(csv.DictReader(stream, delimiter='\t'))
            self.assertEqual([r['record_key'] for r in selected], [table[0][0], table[1][0]])
            metadata = json.loads((directory / 'metadata.json').read_text())['files']['icons.tsv.gz']
            self.assertEqual(metadata, dict(count=2, sha256=icons.hashfile(directory / 'icons.tsv.gz')))
            prepare = Path(__file__).resolve().parents[3] / 'scripts/prepare_subset.py'
            spec = importlib.util.spec_from_file_location('icons_prepare_contract', prepare)
            entrypoint = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(entrypoint)
            file_entry, file_sources = entrypoint.read_manifest(directory / 'icons.tsv.gz')
            self.assertEqual(file_entry['count'], 2)
            self.assertEqual(file_sources['janus']['repo'], sources['janus'][0])
            np.savez(out, ids=ids[:-1], values=np.zeros((4,5)), norm=np.ones(4))
            with self.assertRaisesRegex(ValueError, 'Invalid IDs'):
                icons.scan(root, ids)


if __name__ == '__main__':
    unittest.main()

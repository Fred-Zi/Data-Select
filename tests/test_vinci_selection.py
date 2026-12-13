"""CPU tests for Vinci-only selection using tiny, interleaved frozen catalogs."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.native_rows import dataset_dir
from experiments.tive.run_local import calibrate_vinci, extract_block, scan, DIM
from experiments.selection_scope import selection_root, reference_positions
from scripts import fetch_selection_inputs as fetch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / 'experiments/public_sources.json').read_bytes())['sources']


class VinciSelectionTest(unittest.TestCase):
    def test_default_fetch_and_hf_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            repo, revision = SOURCES['vinci']
            cache = parent / ('datasets--' + repo.replace('/', '--'))
            snapshot = cache / 'snapshots' / revision
            snapshot.mkdir(parents=True)
            for root in (parent, cache, snapshot):
                self.assertEqual(dataset_dir(root, repo, revision), snapshot)
            with patch.object(sys, 'argv', ['fetch', '--data-root', str(cache)]), patch.object(fetch, 'fetch') as call:
                fetch.main()
            self.assertEqual(call.call_count, 15)
            self.assertTrue(all(x.args[:3] == (snapshot, repo, revision) for x in call.call_args_list))

    def test_tive_local_reference_and_resume(self):
        calls = []

        class Samples:
            def read(self, index):
                calls.append(index)
                return (index,)

        def model(index):
            return 1., np.ones(DIM, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / 'calibration.npz'
            samples = Samples()
            calibrate_vinci(model, samples, ref, 42, '0')
            calibrate_vinci(model, samples, ref, 42, '1')
            self.assertEqual(set(calls), {42})
            with self.assertRaisesRegex(ValueError, 'Calibration differs'):
                calibrate_vinci(lambda i: (2., model(i)[1]), samples, ref, 42, '2')
            with self.assertRaisesRegex(ValueError, 'Unexpected calibration'):
                calibrate_vinci(model, samples, ref, 41, '2')

            def interrupt(index):
                if index == 44:
                    raise InterruptedError()
                return model(index)

            dst = Path(tmp) / '000000.npz'
            ids = np.arange(42, 46)
            with self.assertRaises(InterruptedError):
                extract_block(dst, ids, samples, interrupt)
            calls.clear()
            extract_block(dst, ids, samples, model)
            self.assertEqual(calls, [44, 45])
            self.assertEqual(scan(Path(tmp), ids), [])

    def test_icons_calibration_excludes_janus(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('create table samples(id integer primary key, file text)')
            db.executemany('insert into samples values(?,?)',
                           [(i, 'janus_x' if i % 32 == 0 else 'vinci_y') for i in range(160)])
            groups = reference_positions(db, np.arange(160), 'vinci')
            self.assertEqual([g[0] for g in groups], [1, 33, 65, 97, 129])
            self.assertTrue(all(len(g) == 31 for g in groups))

    def test_scope_selection_and_export(self):
        for method in ('tive', 'icons'):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                self.exercise(Path(tmp), method)

    def exercise(self, root, method):
        m = root / 'manifests'
        m.mkdir()
        db = sqlite3.connect(m / ('catalog.sqlite' if method == 'tive' else 'design.sqlite'))
        db.execute('create table samples(id integer primary key, file text, pos int, key blob, task text, dev int, stage text)')
        (m / 'pool.json').write_text(json.dumps(dict(sources=SOURCES)))
        with gzip.open(m / 'matched_public_rows.tsv.gz', 'wt') as stream:
            stream.write('record_key\tpool\tpublic_shard\tzero_based_row\tstage\n')
            for i in range(274):
                source = 'janus' if i % 2 == 0 else 'vinci'
                dev = i >= 272
                stage = 'dev' if dev else 'train'
                shard = 'chart2code_1.parquet'
                code = json.dumps([*SOURCES[source], shard, i], separators=(',', ':')).encode()
                key = hashlib.sha256(code).digest()
                db.execute('insert into samples values(?,?,?,?,?,?,?)',
                           (i, source + '_data-00000-of-00160.sqlite', i, key, source + '/chart', dev, stage))
                stream.write(f'{key.hex()}\t{source}\t{shard}\t{i}\t{stage}\n')
        db.commit()
        db.close()
        order = np.arange(272)
        self.assertEqual(selection_root(root, method, 'all', order)[0], root)
        out, ids = selection_root(root, method, 'vinci', order)
        np.testing.assert_array_equal(ids, order[1::2])
        folder = out / 'results/features'
        folder.mkdir(parents=True)
        for i in range(0, len(ids), 128):
            block = ids[i:i+128]
            values = (dict(gradient=np.ones((len(block), 8192), np.float32)) if method == 'tive'
                      else dict(values=np.ones((len(block), 5), np.float32)))
            np.savez(folder / f'{i//128:06}.npz', ids=block, norm=np.ones(len(block), np.float32), **values)
        # Run the actual CPU selector and exporter without loading a model or either dataset.
        runner = ROOT / 'experiments' / method
        setup = 'from run_local import select'
        command = 'select(out, None, root)'
        if method == 'icons':
            setup += ', export_labels'
            command = 'select(out, root); export_labels(out, root)'
        subprocess.run([sys.executable, '-c', 'from pathlib import Path; import sys; '
                        'root=Path(sys.argv[1]); out=root/"vinci"; ' + setup + '; ' + command, str(root)],
                       cwd=runner, check=True)
        with gzip.open(out / f'selection-labels/{method}.tsv.gz', 'rt') as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        self.assertEqual(len(rows), 13 if method == 'tive' else 14)
        self.assertEqual({r['source'] for r in rows}, {'vinci'})
        self.assertTrue(all(int(r['row_index']) in ids for r in rows))
        self.assertFalse((m / 'selection.json').exists())
        np.testing.assert_array_equal(selection_root(root, method, 'vinci', order)[1], ids)
        np.save(out / 'manifests/features.npy', order)
        with self.assertRaises(ValueError):
            selection_root(root, method, 'vinci', order)

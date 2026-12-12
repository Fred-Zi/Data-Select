"""Regression tests for real public Parquet input and historical TIVE row resumes."""
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TIVE))
import run_local
from native_rows import NativeRows


class LocalResumeTests(unittest.TestCase):
    def test_public_parquet_rows_and_shared_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = dict(janus=['Example/Janus', 'rev-j'], vinci=['Example/Vinci', 'rev-v'])
            msgs = [{'role': 'user', 'content': '<image> prompt'}, {'role': 'assistant', 'content': 'answer'}]
            janus = root / 'JanusCode-800K/data/demo-00000-of-00001.parquet'
            vinci = root / 'VinciCoder-1.6M-SFT/chart2code_1.parquet'
            janus.parent.mkdir(parents=True)
            vinci.parent.mkdir(parents=True)
            pq.write_table(pa.table({'category': ['demo'], 'images': [[{'bytes': b'janus'}]],
                                     'messages': [msgs]}), janus)
            pq.write_table(pa.table({'user_content': ['skip', 'prompt'], 'assistant_content': ['x', 'answer'],
                                     'image': [b'x', b'vinci']}), vinci, row_group_size=2)
            specs = []
            for pool, path, name, n in [('janus', janus, 'data/' + janus.name, 1),
                                        ('vinci', vinci, vinci.name, 2)]:
                specs.append(dict(pool=pool, shard_path=name, nrows=n, size=path.stat().st_size,
                                  sha256=run_local.sha(path)))
            contract = dict(sources=ids, shards=specs, vinci_arrow_rows={'data-00000-of-00001.arrow': 2},
                            vinci_partitions=dict(repo='Example/Vinci', revision='rev-v',
                                partitions=[dict(file=vinci.name, global_start=0, global_stop=2)]))
            original = Path.read_bytes

            def read_bytes(path):
                return json.dumps(contract).encode() if path.name == 'public_sources.json' else original(path)

            with patch.object(Path, 'read_bytes', read_bytes):
                for _ in range(2):
                    with NativeRows(root, ids) as raw:
                        for pool, name, shard, pos, task, img in [
                                ('janus', 'janus_demo-00000-of-00001.sqlite', 'data/' + janus.name, 0, 'demo', b'janus'),
                                ('vinci', 'vinci_data-00000-of-00001.sqlite', vinci.name, 1, 'vinci/chart2code_1', b'vinci')]:
                            key = hashlib.sha256(json.dumps([*ids[pool], shard, pos], separators=(',', ':')).encode()).digest()
                            meta, blob = raw.read(name, pos, key, task)
                            self.assertEqual(blob, img)
                            self.assertEqual(meta['messages'][-1]['content'], 'answer')
                            self.assertEqual(meta['row'], pos)
                            with self.assertRaisesRegex(ValueError, 'key mismatch'):
                                raw.read(name, pos, b'bad-key', task)
                with vinci.open('ab') as stream:
                    stream.write(b'changed')
                with NativeRows(root, ids) as raw, self.assertRaisesRegex(ValueError, 'size mismatch'):
                    raw.read('vinci_data-00000-of-00001.sqlite', 1, key, 'chart2code_1')

    def test_complete_features_export_resumable_public_labels_without_raw_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests, features = root / 'manifests', root / 'results/features'
            manifests.mkdir()
            features.mkdir(parents=True)
            ids = np.arange(20, dtype=np.int64)
            np.save(manifests / 'features.npy', ids)
            (manifests / 'plan.json').write_text(json.dumps(dict(N=20, K=2)))
            db = sqlite3.connect(manifests / 'catalog.sqlite')
            db.execute('create table samples(id integer primary key, file, pos, key, dev, task)')
            repo = run_local.sources()['vinci']
            for i in ids.tolist():
                key = hashlib.sha256(json.dumps([*repo, 'chart2code_1.parquet', i],
                                                separators=(',', ':')).encode()).digest()
                db.execute('insert into samples values(?,?,?,?,?,?)',
                           (i, 'vinci_data-00000-of-00160.sqlite', i, key, 0, 'vinci/chart2code_1'))
            db.commit()
            db.close()
            np.savez(features / '000000.npz', ids=ids, gradient=np.ones((20, run_local.DIM), dtype=np.float32),
                     norm=np.ones(20, dtype=np.float32))
            run_local.select(root, None)
            dst = root / 'selection-labels/tive.tsv.gz'
            with gzip.open(dst, 'rt') as stream:
                lines = [l.rstrip().split('\t') for l in stream]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0], ['selection_rank', 'selected', 'record_key', 'source', 'shard', 'row_index'])
            self.assertEqual([r[3:5] for r in lines[1:]], [['vinci', 'chart2code_1.parquet']] * 2)
            self.assertEqual([int(r[5]) for r in lines[1:]], np.load(manifests / 'final.npy').tolist())
            saved = dst.stat().st_mtime_ns
            run_local.select(root, None)
            self.assertEqual(saved, dst.stat().st_mtime_ns)

    def test_partial_torn_tail_resumes_by_row_and_validates_existing_blocks(self):
        class Samples:
            def read(self, key):
                return key, b'fixture'

        evaluated = []

        def evaluate(key, blob):
            evaluated.append(key)
            return float(key), np.full(run_local.DIM, key, dtype='f4')

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            dst = folder / '000000.npz'
            partial = dst.with_suffix('.partial')
            payload = np.ones(run_local.DIM, dtype='<f4').tobytes()
            partial.write_bytes(struct.pack('<Qf', 1, 1.) + payload + b'torn')
            order = np.array([1, 2, 3], dtype='int64')
            run_local.extract_block(dst, order, Samples(), evaluate)
            self.assertEqual(evaluated, [2, 3])
            self.assertFalse(partial.exists())
            self.assertEqual(run_local.scan(folder, order), [])
            with self.assertRaisesRegex(ValueError, 'invalid gradient archive'):
                run_local.scan(folder, order[::-1])

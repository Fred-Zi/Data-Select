import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import historical_sft as history


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def commit(root, stage, filename, rows, size, adapter=None):
    path = root / 'results' / stage / '000000.json'
    write(path, rows)
    digest = history.hashfile(root / 'manifests' / filename)
    write(root/'acks'/stage/'000000.json', dict(order=digest, count=size, sha256=history.hashfile(path)))
    write(path.parent/'done.json', dict(order=digest, n=size, blocks=1, stage=stage, adapter=adapter))


class HistoricalSftTest(unittest.TestCase):
    def test_frozen_training_coverage_and_paired_dev_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / 'manifests'
            manifest.mkdir()
            train = np.array([4, 2], dtype=np.int64)
            dev = np.array([7, 9], dtype=np.int64)
            np.save(manifest/'final.npy', train)
            np.save(manifest/'dev.npy', dev)
            ranking = manifest/'selected_ids.tsv.gz'
            ranking.write_bytes(b'fixture')
            write(manifest/'plan.json', dict(K=2))
            write(manifest/'selection.json', dict(K=2, order_sha256=history.hashfile(manifest/'final.npy'),
                                                  ids_sha256=history.hashfile(ranking)))
            with closing(sqlite3.connect(manifest/'design.sqlite')) as db, db:
                db.execute('create table samples(id integer,key blob,stage text)')
                for i in [4, 2, 7, 9]:
                    db.execute('insert into samples values(?,?,?)', (i, bytes([i]), 'train' if i in train else 'eval'))
            np.testing.assert_equal(history.train_order(root), train)
            adapter = root/'adapters/final/adapter_model.safetensors'
            adapter.parent.mkdir(parents=True)
            adapter.write_bytes(b'weights')
            write(adapter.parent/'adapter_config.json', {})
            commit(root, 'final', 'final.npy', dict(steps=[dict(ids=[4, 2], keys=['04', '02'])]), 2,
                   history.hashfile(adapter))
            summary = history.verify_training(root, train)
            self.assertEqual(summary['train_count'], 2)
            for stage in ['dev_base', 'dev']:
                history.bind_dev(root, stage, dict(model=stage))
                block = [dict(id=int(i), key=bytes([i]).hex(), tokens=n, loss_sum=n*(2 if stage=='dev_base' else 1))
                         for n, i in enumerate(dev, 1)]
                if stage == 'dev':
                    block[0]['reload_generation'] = [1, 2]
                commit(root, stage, 'dev.npy', block, 2)
            metrics = history.evaluate_dev(root, dev, summary)
            self.assertEqual((metrics['tokens'], metrics['base_dev_token_nll'], metrics['dev_token_nll']), (3, 2, 1))
            self.assertEqual(metrics['reload_generation'], [1, 2])
            with self.assertRaisesRegex(ValueError, 'different weights'):
                history.bind_dev(root, 'dev', dict(model='changed'))
            with self.assertRaisesRegex(ValueError, 'row order'):
                history.verify_training(root, train[::-1])
            adapter.write_bytes(b'different weights')
            with self.assertRaisesRegex(ValueError, 'Final LoRA'):
                history.verify_training(root, train)


if __name__ == '__main__':
    unittest.main()

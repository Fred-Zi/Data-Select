import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_selected
from selection_labels import icons_order, quota, tive_order


class SelectionTest(unittest.TestCase):
    def test_icons_ties_and_saved_membership(self):
        ids = np.arange(20) * 2
        keys = np.array([f'{i:02}' for i in range(19, -1, -1)], dtype='S64')
        values = np.zeros((20, 5), dtype=np.float32)
        values[:2] = 1.
        scores = dict(keys=keys, scores=values, votes=np.array([5, 5] + [0]*18))
        receipt = dict(thresholds=np.percentile(values, 90, axis=0), votes_histogram=[18, 0, 0, 0, 0, 2])
        final = ids[[1, 0]]
        np.random.default_rng(42).shuffle(final)
        order, _ = icons_order(ids, keys, scores, receipt, final, (3, 6, 9))
        self.assertEqual(order.tolist(), [1, 0, 19, 18, 17, 16, 15, 14, 13])
        with self.assertRaises(ValueError):
            icons_order(ids, keys, scores, receipt, ids[:1], (3, 6, 9))
        scores['votes'][1] = 1
        with self.assertRaises(ValueError):
            icons_order(ids, keys, scores, receipt, final, (3, 6, 9))

    def test_tive_preserves_original_and_never_repeats(self):
        ids = 11 + np.arange(40)
        names = ['a.parquet', 'b.parquet']
        task = np.repeat([0, 1], 20)
        scores = dict(gradient_norm=np.ones(40), influence=np.arange(40) * 0.01)
        receipt = dict(tasks=['vinci/a', 'vinci/b'], allocation=[2, 2], task_mean_gradient_norm=[1., 1.])
        first = ids[[33, 11, 18, 39]]
        def select():
            return tive_order(ids, names, task, scores, receipt, first, (4, 8, 12))
        order, meta = select()
        np.testing.assert_array_equal(ids[order[:4]], first)
        np.testing.assert_array_equal(order, select()[0])
        self.assertEqual(len(set(order)), 12)
        for i, level in enumerate(meta['task_quotas'], 1):
            self.assertEqual(list(level.values()), [2*i, 2*i])
            self.assertEqual(np.bincount(task[order[:4*i]]).tolist(), [2*i, 2*i])
        first[1] = first[2]
        with self.assertRaises(ValueError):
            select()

    def test_quota_limits(self):
        self.assertEqual(quota(np.array([1, 10]), [9, 1], 5).tolist(), [1, 4])
        self.assertEqual(quota(np.array([5, 10]), [0, 0], 5).tolist(), [3, 2])

    @patch.object(run_selected.subprocess, 'run')
    @patch.object(run_selected, 'prepare')
    @patch.object(run_selected, 'export')
    def test_queue(self, export, prepare, launch):
        with TemporaryDirectory() as folder:
            (Path(folder)/'config.json').write_text(json.dumps({}))
            run_selected.main(['--methods', 'icons', 'tive', '--phase', 'all', '--model-dir', folder,
                               '--num-gpus', '4', '--batch-size', '2', '--resume', '--raw-local-only'])
        self.assertEqual(export.call_count, 2)
        self.assertEqual(prepare.call_count, 2)
        self.assertTrue(prepare.call_args.kwargs['local_only'])
        calls = [list(map(str, c.args[0])) for c in launch.call_args_list]
        self.assertEqual([Path(c[2]).name for c in calls], ['train.py']*2+['infer.py']*6)
        self.assertEqual([c[c.index('--batch-size')+1] for c in calls], ['2']*2+['1']*6)
        self.assertEqual(len(set(c[c.index('--output-dir')+1] for c in calls)), 8)
        for c in calls[:2]:
            self.assertIn('--resume', c)
            self.assertIn('8192', c)
        for c in calls[2:]:
            self.assertNotIn('--local-only', c)

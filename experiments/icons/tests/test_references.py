"""ICONS Vinci reference portability, concurrent startup and restart safety."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_local as icons


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'manifests').mkdir()
        self.ids = np.array([1172747, 2293528])
        self.cache = self.root / 'manifests/vinci_references.npz'
        self.folder = self.root / 'results/features'

    def test_workers_share_new_basis_and_resume(self):
        calls = []
        # The archived first probe would have failed the 0.995 threshold.
        old = np.zeros(5120, dtype=np.float32)
        old[0] = 1
        def project(item):
            calls.append(item)
            row = old.copy()
            row[0] = 0.968354
            row[1 if item == self.ids[0] else 2] = np.sqrt(1 - row[0] ** 2)
            return row

        self.assertTrue(icons.use_local_references(self.root))
        with ThreadPoolExecutor(4) as pool:
            refs = list(pool.map(lambda d: icons.local_references(self.root, self.ids, project, d), range(4)))
        (self.folder / '000000.partial').write_bytes(b'prefix')
        self.assertTrue(icons.use_local_references(self.root))
        again = icons.local_references(self.root, self.ids, project, 0)
        self.assertEqual(calls, self.ids.tolist())
        self.assertLess(float(again[0] @ old), 0.995)
        for worker in refs:
            np.testing.assert_array_equal(worker, again)
            self.assertGreater(float(worker[0] @ again[0]), 0.995)
        with self.assertRaisesRegex(ValueError, 'IDs'):
            icons.local_references(self.root, self.ids[::-1], project, 1)
        with self.cache.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            icons.use_local_references(self.root)
        self.cache.unlink()
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            icons.use_local_references(self.root)

    def test_corrupt_or_interrupted_setup_publishes_nothing(self):
        for value in [0, np.nan, 2]:
            with self.assertRaisesRegex(ValueError, 'Invalid local'):
                icons.local_references(self.root, self.ids, lambda i: np.full(5120, value, np.float32), 0)
        def interrupt(item):
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            icons.local_references(self.root, self.ids, interrupt, 0)
        self.assertFalse(self.cache.exists())
        self.assertFalse((self.folder / 'reference.json').exists())

    def test_never_mix_legacy_scores_with_new_references(self):
        self.folder.mkdir(parents=True)
        partial = self.folder / '000000.partial'
        partial.touch()
        self.assertTrue(icons.use_local_references(self.root))
        partial.write_bytes(b'prefix')
        self.assertFalse(icons.use_local_references(self.root))
        partial.rename(partial.with_suffix('.npz'))
        self.assertFalse(icons.use_local_references(self.root))
        self.cache.touch()
        with self.assertRaisesRegex(ValueError, 'Unbound'):
            icons.use_local_references(self.root)


if __name__ == '__main__':
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from schedule import Schedule
from selection_labels import CUTS, POOLS, load_map


class ScheduleTest(unittest.TestCase):
    def test_exact_prefixes_and_restarts(self):
        for n in (1505863, 1453967, 1380096):
            ends = tuple((n*i+5)//10 for i in range(1, 4))
            plan = Schedule(ends, 16)
            resume = Schedule(ends, 16)
            previous = 0
            for i, end in enumerate(ends):
                a = i*plan.steps
                batches = [plan.batch(s) for s in range(a, a+plan.steps)]
                self.assertTrue(1 <= min(map(len, batches)) <= max(map(len, batches)) <= 16)
                segment = np.concatenate(batches)
                np.testing.assert_array_equal(np.sort(segment), np.arange(previous, end))
                np.testing.assert_array_equal(segment, resume.orders[i])
                self.assertFalse(np.array_equal(segment, Schedule(ends, 16, 43).orders[i]))
                self.assertEqual(plan.milestones()[a+plan.steps], (i+1)*10)
                previous = end

    def test_uneven_rank_assignment(self):
        plan = Schedule((7, 15, 22), 4)
        seen = []
        for step in range(plan.total):
            batch = plan.batch(step)
            for rank in range(4):
                seen.extend(batch[rank::4])
        self.assertEqual(sorted(seen), list(range(22)))

    def test_bad_boundaries(self):
        for ends in ((0, 1, 2), (3, 2, 7), (3, 6, 6)):
            with self.assertRaises(ValueError):
                Schedule(ends, 4)

    def test_shipped_maps(self):
        self.assertEqual(Schedule(CUTS, 16).milestones(), {9412: 10, 18824: 20, 28236: 30})
        for method, (n, k, _) in POOLS.items():
            ids, names, shard, row = load_map(method)
            self.assertTrue(k <= CUTS[0] < CUTS[-1] <= n)
            self.assertEqual((len(ids), len(shard), len(row)), (n, n, n))
            self.assertTrue(np.all(ids[1:] > ids[:-1]))
            self.assertEqual(len(names), 15)


if __name__ == '__main__':
    unittest.main()

"""Run optional CUDA smoke with RUN_LOCAL_BLOCKS_CUDA_TESTS=1 and two allocated GPUs."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from experiments import local_blocks


def record_scores(device, blocks, root):
    import torch

    if torch.cuda.device_count() != 1 or os.environ['CUDA_VISIBLE_DEVICES'] != device:
        raise RuntimeError('worker is not isolated to its assigned GPU')
    for block in blocks:
        value = (torch.tensor(block, device='cuda:0') + 1).item()
        with (root / f'{block}.json').open('x') as stream:
            json.dump([device, value], stream)


def fail_after_peer_starts(device, blocks, root):
    (root / f'{blocks[0]}.pid').write_text(str(os.getpid()))
    deadline = time.monotonic() + 60
    while len(list(root.glob('*.pid'))) != 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    if blocks[0] == 0:
        raise RuntimeError('injected failure')
    time.sleep(90)


class LocalBlocksTest(unittest.TestCase):
    def test_lock_is_exclusive_and_released(self):
        with tempfile.TemporaryDirectory() as folder:
            with local_blocks.state_lock(folder):
                with self.assertRaisesRegex(RuntimeError, 'Another selection process'):
                    with local_blocks.state_lock(folder):
                        pass
            with local_blocks.state_lock(folder):
                pass

    def test_only_missing_ids_are_assigned_in_round_robin_order(self):
        assignments = {}
        def record(device, blocks, _):
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], device)
            assignments[device] = blocks
        with patch.dict(os.environ):
            for rank in (0, 1):
                local_blocks._worker_entry(rank, ['GPU-abc', 'GPU-xyz'], [1, 4, 6], record, None)
        self.assertEqual(assignments, {'GPU-abc': [1, 6], 'GPU-xyz': [4]})

    @unittest.skipUnless(os.environ.get('RUN_LOCAL_BLOCKS_CUDA_TESTS') == '1', 'requires two allocated GPUs')
    def test_two_cuda_workers_resume_and_reap_failed_peer(self):
        import torch
        from torch.multiprocessing.spawn import ProcessRaisedException

        self.assertGreaterEqual(torch.cuda.device_count(), 2)
        devices = local_blocks.visible_devices(2)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def run_missing(limit):
                missing = [i for i in range(limit) if not (root / f'{i}.json').exists()]
                local_blocks.run_blocks(missing, 2, root, record_scores, root)

            run_missing(2)
            initial = [(root / f'{i}.json').stat().st_mtime_ns for i in range(2)]
            run_missing(4)
            self.assertEqual(initial, [(root / f'{i}.json').stat().st_mtime_ns for i in range(2)])
            self.assertEqual([json.loads((root / f'{i}.json').read_text()) for i in range(4)],
                             [[devices[i % 2], i + 1] for i in range(4)])
            with self.assertRaisesRegex(ProcessRaisedException, 'injected failure'):
                local_blocks.run_blocks([0, 1], 2, root, fail_after_peer_starts, root)
            pids = [int(path.read_text()) for path in root.glob('*.pid')]
            self.assertEqual(len(pids), 2)
            self.assertFalse(any(Path(f'/proc/{pid}').exists() for pid in pids))
            with local_blocks.state_lock(root):
                pass


if __name__ == '__main__':
    unittest.main()

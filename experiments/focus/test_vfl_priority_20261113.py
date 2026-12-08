import json
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch
import vfl_priority_20261113 as priority
from runtime import atomic_json


class SchedulingTests(unittest.TestCase):
    def test_pair_lock_excludes_second_worker_and_releases(self):
        with tempfile.TemporaryDirectory() as temp:
            lock=Path(temp)/'pair.lock'
            def try_claim():
                with priority.claim(lock) as owned:return owned
            with ThreadPoolExecutor(max_workers=1) as pool:
                with priority.claim(lock) as owned:
                    self.assertTrue(owned)
                    self.assertFalse(pool.submit(try_claim).result())
                self.assertTrue(pool.submit(try_claim).result())

    def test_resume_requires_every_original_arm_and_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);atomic_json(root/'protocol.json',{})
            atomic_json(root/'dev_frozen.json',dict(protocol_sha256=priority.sha(root/'protocol.json'),generation_layers={'chart':[-1,6,18,19,30]}))
            pair=dict(id='fixture',task='chart')
            with patch.object(priority,'ROOT',root):
                paths=priority.expected_paths(pair,'dev','generate')
                self.assertEqual(len(paths),10)
                for p in paths[:-1]:atomic_json(p,dict(protocol_sha256=priority.sha(root/'protocol.json')))
                self.assertFalse(priority.complete(pair,'dev','generate'))
                atomic_json(paths[-1],dict(protocol_sha256='wrong'))
                with self.assertRaises(AssertionError):priority.complete(pair,'dev','generate')
                atomic_json(paths[-1],dict(protocol_sha256=priority.sha(root/'protocol.json')))
                self.assertTrue(priority.complete(pair,'dev','generate'))

if __name__=='__main__':unittest.main()

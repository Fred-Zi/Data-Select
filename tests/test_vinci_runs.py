import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import infer_runs


class Milestones(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.folder = self.root / 'random/checkpoint-20pct'
        self.folder.mkdir(parents=True)
        self.cfg = dict(method='random', milestones={'18824': 20}, ends=[150586, 301173, 451759])
        (self.folder / 'progress.json').write_text(json.dumps(dict(global_step=18824, run=self.cfg)))
        for name in ('adapter_config.json', 'adapter_model.safetensors'):
            (self.folder/name).write_bytes(b'ok')

    @patch.object(infer_runs.subprocess, 'run')
    def test_only_ready(self, launch):
        options = ['--methods', 'random', '--runs-root', str(self.root), '--base-model', 'tiny']
        with self.assertRaises(FileNotFoundError):
            infer_runs.main(options)
        infer_runs.main(options + ['--only-ready', '--local-only'])
        cmd = launch.call_args.args[0]
        self.assertIn(self.folder, cmd)
        self.assertIn(Path('runs/vinci30-inference/random/checkpoint-20pct'), cmd)
        self.assertIn('--local-only', cmd)
        self.assertEqual(launch.call_count, 1)

    def test_wrong_budget(self):
        self.cfg['ends'][-1] -= 1
        (self.folder/'progress.json').write_text(json.dumps(dict(global_step=18824, run=self.cfg)))
        with self.assertRaises(ValueError):
            infer_runs.jobs(self.root, self.root/'pred', ['random'], [20])

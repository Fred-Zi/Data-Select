import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.vinci import inputs
from scripts import infer


class InferenceCliTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        env = patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        self.args = ['--inputs', str(self.root / 'inputs'), '--splits', 'svg', '--local-only']

    def test_prepare_only_does_not_require_model_or_gpu(self):
        with patch.object(infer, 'prepare_inputs') as prepare:
            infer.main(self.args + ['--prepare-only'])
        prepare.assert_called_once_with(self.root / 'inputs', ['svg'], offline=True)

    def test_no_network_for_missing_offline_split(self):
        with patch.object(inputs, 'asset') as fetch, self.assertRaises(FileNotFoundError):
            infer.main(self.args + ['--prepare-only'])
        fetch.assert_not_called()

    def test_rejects_duplicate_split_and_missing_lora(self):
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            infer.main(['--splits', 'web', 'web', '--prepare-only'])
        with patch.object(infer, 'prepare_inputs') as prepare, self.assertRaisesRegex(ValueError, 'Missing'):
            infer.main(self.args + ['--base-model', str(self.root), '--lora-ckpt', str(self.root),
                                    '--output-dir', str(self.root / 'output')])
        prepare.assert_not_called()

    def test_routes_local_checkpoint_to_parallel_generation(self):
        base = self.root / 'base'
        adapter = self.root / 'checkpoint-20pct'
        out = self.root / 'predictions'
        base.mkdir()
        adapter.mkdir()
        (base / 'config.json').write_text(json.dumps({'model_type': 'qwen3_vl'}))
        (adapter / 'adapter_config.json').write_text(json.dumps({'peft_type': 'LORA'}))
        (adapter / 'adapter_model.safetensors').write_bytes(b'fixture')
        with patch.object(infer, 'prepare_inputs', return_value=self.root / 'inputs'), \
             patch('evaluation.vinci.parallel_generate.generate_parallel') as generate:
            infer.main(self.args + ['--base-model', str(base), '--lora-ckpt', str(adapter),
                                    '--output-dir', str(out), '--num-gpus', '4', '--batch-size', '2', '--limit', '3'])
        generate.assert_called_once_with(base, adapter, self.root / 'inputs', out, ['svg'], 3, num_gpus=4, batch_size=2)


if __name__ == '__main__':
    unittest.main()

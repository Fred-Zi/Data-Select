import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/eval_vinci.py'
spec = importlib.util.spec_from_file_location('vinci_eval_cli', SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class EvalCliTest(unittest.TestCase):
    def test_full_run_routes_key_only_to_judge(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base, ckpt = root / 'base', root / 'ckpt'
            base.mkdir()
            ckpt.mkdir()
            (base / 'config.json').write_text(json.dumps({'model_type': 'qwen3_vl'}))
            (ckpt / 'adapter_config.json').write_text(json.dumps({'peft_type': 'LORA'}))
            (ckpt / 'adapter_model.safetensors').write_bytes(b'test')
            modules = {name: Mock() for name in ('inputs', 'score', 'judge')}
            args = [str(SCRIPT), '--base-model', str(base), '--lora-ckpt', str(ckpt),
                    '--inputs', str(root / 'inputs'), '--output-dir', str(root / 'out'),
                    '--splits', 'chart600', '--limit', '1']
            def launch(cmd, *, check):
                self.assertTrue(check)
                self.assertNotIn('test-rubric-key', cmd)
                self.assertNotIn('VINCI_JUDGE_API_KEY', os.environ)
                self.assertNotIn('POIXE_API_KEY', os.environ)
                self.assertIn(str(ckpt), cmd)
                self.assertIn('generate', cmd)
            with patch.dict(os.environ, {'VINCI_JUDGE_API_KEY': 'test-rubric-key'}), \
                 patch.dict(sys.modules, modules), patch.object(sys, 'argv', args), \
                 patch.object(cli.subprocess, 'run', side_effect=launch) as child:
                cli.main()
            child.assert_called_once()
            modules['score'].score.assert_called_once()
            modules['judge'].judge.assert_called_once()
            kw = modules['judge'].judge.call_args.kwargs
            self.assertEqual(kw['api_key'], 'test-rubric-key')
            self.assertEqual(kw['model'], 'gpt-6-luna')
            self.assertEqual(kw['base_url'], 'https://api.poixe.com/v1')

    def test_missing_local_path_stays_local(self):
        with self.assertRaisesRegex(ValueError, 'not found'):
            cli.model_path('/missing-test-vinci-model-dir', adapter=False)

    def test_judge_only_resolves_chart_inputs_for_a_cached_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            modules = {name: Mock() for name in ('inputs', 'judge')}
            args = [str(SCRIPT), '--phase', 'judge', '--inputs', str(root),
                    '--output-dir', str(root / 'out')]
            with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, modules), \
                 patch.object(sys, 'argv', args), patch.object(sys.stdin, 'isatty', return_value=False):
                cli.main()
            charts = ['chart600', 'chart1800']
            modules['inputs'].prepare_inputs.assert_called_once_with(root.resolve(), charts)
            called = modules['judge'].judge.call_args
            self.assertEqual(called.args[2], charts)
            self.assertFalse(called.kwargs['api_key'])


if __name__ == '__main__':
    unittest.main()

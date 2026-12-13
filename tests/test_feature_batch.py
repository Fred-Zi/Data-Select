"""CPU regression tests. The tiny model test needs the selection Python packages, no checkpoints."""
import argparse
from contextlib import nullcontext, redirect_stderr
import io
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.feature_batch import batch_gradients, pending_rows
from experiments.local_blocks import batch_sizes, saved_rows, row_saved, run_features, validate_batches


def simulated_worker(device, blocks, args):
    for i in blocks:
        for _ in range(i + 1):
            row_saved(args)
    (args.output / f'{device}.txt').write_text(str(args.gpu_batch))


class FeatureBatchTest(unittest.TestCase):
    def test_settings_and_resume(self):
        self.assertEqual(batch_sizes('2,4'), (2, 4))
        for bad in ['2,', '0', '-2', 'x']:
            with self.assertRaises(argparse.ArgumentTypeError):
                batch_sizes(bad)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for block in [0, 1]:
                (folder / f'{block:06}.partial').write_bytes(bytes(37))
            self.assertEqual(saved_rows(folder, 258, [1, 2], 10), 131)

    @unittest.skipUnless(find_spec('torch'), 'requires torch multiprocessing')
    def test_progress_across_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(output=Path(tmp), state_dir=Path(tmp), num_gpus=2,
                                      no_progress=False, batch_size=(2, 4), stage='features')
            validate_batches(argparse.ArgumentParser(), args)
            folder = args.output / 'results/features'
            folder.mkdir(parents=True)
            (folder / '000000.partial').write_bytes(bytes(127))
            bar = io.StringIO()
            with patch('experiments.local_blocks.visible_devices', return_value=['3', '7']), redirect_stderr(bar):
                run_features('Test', [0, 1], None, 130, 1, simulated_worker, args)
            self.assertIn('127/130', bar.getvalue())
            self.assertIn('130/130', bar.getvalue())
            self.assertEqual(list(args.counters), [1, 2])
            self.assertEqual((args.output / '3.txt').read_text(), '2')
            self.assertEqual((args.output / '7.txt').read_text(), '4')

    @unittest.skipUnless(find_spec('torch'), 'requires torch')
    def test_tail_and_oom_preserve_rows(self):
        import torch
        calls = []
        def batch(chunk):
            calls.append(chunk)
            if len(chunk) > 2:
                raise torch.cuda.OutOfMemoryError
            return [n*n for n in chunk]
        rows = list(pending_rows(range(3, 10), 4, lambda n: n*n, batch))
        self.assertEqual(rows, [(n, n*n) for n in range(3, 10)])
        self.assertEqual([len(c) for c in calls], [4, 2, 2, 2])

    @unittest.skipUnless(find_spec('peft') and find_spec('transformers'), 'requires selection environment')
    def test_qwen3_vl_lora_gradients(self):
        import torch
        from peft import get_peft_model, LoraConfig
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        torch.manual_seed(42)
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=100, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16, use_cache=False,
                             rope_scaling={'rope_type': 'default', 'mrope_section': [2, 3, 3]}),
            vision_config=dict(hidden_size=32, intermediate_size=48, num_heads=2, depth=2, patch_size=2,
                               temporal_patch_size=1, out_hidden_size=32, num_position_embeddings=16,
                               deepstack_visual_indexes=[0]),
            image_token_id=95, video_token_id=96, vision_start_token_id=93, vision_end_token_id=94)
        base = Qwen3VLForConditionalGeneration(config)
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, init_lora_weights=False,
            target_modules=r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'))
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        entries = []
        for width, length in ((2, 3), (4, 5)):
            prefix = [1, 93] + [95]*(width//2) + [94, 2]
            ids = torch.tensor([prefix + list(range(3, 3+length)) + [99]])
            inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                          pixel_values=torch.randn(width*2, 12), image_grid_thw=torch.tensor([[1, 2, width]]))
            entries.append((inputs, len(prefix), length))
        for attention_only in (True, False):
            for name, p in model.named_parameters():
                p.requires_grad_('lora_' in name and (not attention_only or '.self_attn.' in name))
            params = [p for p in model.parameters() if p.requires_grad]
            grads = batch_gradients(entries, base, model, params, set(), 0, lambda *_: nullcontext())
            # Compare against ordinary independent backwards on the unpadded inputs.
            for i, (x, start, length) in enumerate(entries):
                hidden = base.model(**x, use_cache=False, return_dict=True).last_hidden_state
                logits = base.lm_head(hidden[0, start-1:start-1+length])
                loss = torch.nn.functional.cross_entropy(logits, x['input_ids'][0, start:start+length])
                expected = torch.autograd.grad(loss, params)
                for g, e in zip(grads, expected, strict=True):
                    torch.testing.assert_close(g[i], e, atol=2e-6, rtol=1e-4)

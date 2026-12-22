import hashlib
import io
import json
import os
import tempfile
import unittest
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if any(find_spec(name) is None for name in ('torch', 'transformers', 'tqdm')):
    raise unittest.SkipTest('Install envs/infer.txt for the batched decoder tests')

import torch
from tqdm import tqdm

from evaluation.vinci import batch_decode, parallel_generate


class EncodedBatch(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


def encode_rows(lengths):
    def encode(processor, split, rows):
        sizes = [lengths[row[0]] for row in rows]
        width = max(sizes)
        return EncodedBatch(
            input_ids=torch.tensor([[0] * (width - n) + [20] * n for n in sizes]),
            attention_mask=torch.tensor([[0] * (width - n) + [1] * n for n in sizes]),
            image_grid_thw=torch.tensor([[1, 2, n] for n in sizes]),
        )
    return encode


class BatchedDecodingTests(unittest.TestCase):
    def test_records_unpadded_lengths_and_crops_at_each_rows_eos(self):
        model = SimpleNamespace(device='cpu', generation_config=SimpleNamespace(eos_token_id=[98, 99]))
        processor = SimpleNamespace(decode=lambda tokens, **kw: ','.join(map(str, tokens)))
        rows = [('14', 'prompt', None), ('9', 'longer', None)]

        def generate(input_ids, **kwargs):
            self.assertEqual(kwargs['num_beams'], 3)
            self.assertTrue(kwargs['do_sample'])
            return torch.cat([input_ids, torch.tensor([[7, 99, 0], [12, 10, 11]])], dim=1)

        model.generate = Mock(side_effect=generate)
        with patch.object(batch_decode, '_encode', side_effect=encode_rows({'14': 1, '9': 5})), \
             patch.dict(batch_decode.CAPS, svg=3), patch('transformers.set_seed') as seeded:
            results = batch_decode.predict_batch(model, processor, 'svg', rows)
        model.generate.assert_called_once()
        seeded.assert_called_once_with(results[0]['seed'])
        self.assertEqual([r['seed'] for r in results], [results[0]['seed']] * 2)
        self.assertEqual([r['batch_ids'] for r in results], [['14', '9']] * 2)
        self.assertEqual([r['text'] for r in results], ['7,99', '12,10,11'])
        self.assertEqual([r['output_tokens'] for r in results], [2, 3])
        self.assertEqual([r['finish_reason'] for r in results], ['stop', 'length'])
        self.assertEqual([r['prompt_tokens'] for r in results], [1, 5])
        self.assertEqual([r['image_grid_thw'] for r in results], [[[1, 2, 1]], [[1, 2, 5]]])

    def test_context_limited_rows_keep_individual_budgets_and_order(self):
        model = SimpleNamespace(device='cpu', generation_config=SimpleNamespace(eos_token_id=99))

        def generate(input_ids, max_new_tokens, **kwargs):
            return torch.cat([input_ids, torch.ones((len(input_ids), max_new_tokens), dtype=torch.long)], dim=1)

        model.generate = Mock(side_effect=generate)
        processor = SimpleNamespace(decode=lambda tokens, **kw: 'x' * len(tokens))
        rows = [(key, 'prompt', None) for key in 'abcd']
        with patch.object(batch_decode, '_encode', side_effect=encode_rows({'a': 3, 'b': 8, 'c': 5, 'd': 8})), \
             patch.object(batch_decode, 'CONTEXT', 10), patch.dict(batch_decode.CAPS, chem=4), \
             patch('transformers.set_seed'):
            results = batch_decode.predict_batch(model, processor, 'chem', rows)
        self.assertEqual(model.generate.call_count, 2)
        self.assertEqual([r['effective_max_new_tokens'] for r in results], [4, 2, 4, 2])
        self.assertEqual([r['prompt_tokens'] for r in results], [3, 8, 5, 8])
        self.assertEqual([r['finish_reason'] for r in results], ['length'] * 4)
        self.assertEqual([r['text'] for r in results], ['xxxx', 'xx', 'xxxx', 'xx'])


class BatchSchedulingTests(unittest.TestCase):
    def test_worker_counts_only_predictions_successfully_saved(self):
        jobs = [parallel_generate.Batch('chem', [(key, 'prompt', None)], {key: 'hash'}, 'sig')
                for key in ('a', 'b')]
        written = [4, 0]
        with patch.dict(os.environ), patch('transformers.utils.logging.disable_progress_bar'), \
             patch.object(parallel_generate.legacy, '_load', return_value=(None, None)), \
             patch.object(parallel_generate.legacy, '_predict', return_value={'text': 'fixture'}), \
             patch.object(parallel_generate.legacy, '_atomic_json', side_effect=[None, OSError('disk full')]) as save:
            with self.assertRaisesRegex(OSError, 'disk full'):
                parallel_generate._run_worker(1, ['0', '1'], [[], jobs], None, None, Path('out'), 1, written)
        self.assertEqual([call.args[0].name for call in save.call_args_list], ['a.prediction.json', 'b.prediction.json'])
        self.assertEqual(written, [4, 1])

    def test_model_identity_matches_published_single_and_batched_runs(self):
        # Captured from eval/vinci at 2105dec with these fixture weights and versions.
        published = {
            1: '548a42f373da1d48f041a0d94219879d079f8a6207e30cd3ee0e9a08d2cc2f91',
            2: 'f8283d7ce605494b5671454d8b8710c861544e2ef018f80c6c07e97a581fe286',
        }
        with tempfile.TemporaryDirectory() as folder, patch.object(parallel_generate.legacy, 'version', return_value='fixture'):
            root = Path(folder)
            for filename in ('model.safetensors', 'adapter_config.json', 'adapter_model.safetensors'):
                (root / filename).write_bytes(b'fixture')
            for size, expected in published.items():
                with self.subTest(batch_size=size):
                    identity = parallel_generate._model_identity(root, root, size)
                    actual = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    self.assertEqual(actual, expected)

    def test_resume_progress_counts_requested_rows_and_skips_cuda_when_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / 'out'
            splits = ['chem', 'plot']
            identity = {'protocol': 'fixture'}
            (root / 'image.bin').write_bytes(b'image fixture')

            def save(job, key):
                path = out / 'predictions' / job.split / f'{key}.prediction.json'
                path.write_text(json.dumps(dict(id=key, text='prediction', output_tokens=1,
                                                run_signature=job.signature, image_sha256=job.pending[key])))

            for split, length in zip(splits, (4, 2)):
                rows = [dict(id=str(i), prompt='test', image='image.bin') for i in range(length)]
                (root / f'{split}.json').write_text(json.dumps(rows))
                (out / 'predictions' / split).mkdir(parents=True)
                jobs, requested = parallel_generate._prepare_split(root, out, identity, split, None, 2)
                self.assertEqual(requested, length)
                save(jobs[0], '0')
                if split == 'chem':
                    save(jobs[-1], '3')  # Outside the per-split limit and excluded from the bar.

            def launch(jobs, devices, base, adapter, out, batch_size, progress):
                self.assertEqual((progress.n, progress.total), (2, 5))
                for job in jobs:
                    for key in job.pending:
                        save(job, key)
                        progress.update(1)
                self.assertEqual(progress.n, 5)

            with patch.object(parallel_generate, '_model_identity', return_value=identity), \
                 patch.object(parallel_generate, 'visible_devices', return_value=['4', '7']) as devices, \
                 patch.object(parallel_generate, '_launch', side_effect=launch) as workers, \
                 patch.object(parallel_generate, 'tqdm', wraps=partial(tqdm, file=io.StringIO())) as bars:
                for _ in range(2):
                    parallel_generate.generate_parallel(root, root, root, out, splits, 3, num_gpus=2, batch_size=2)
            devices.assert_called_once_with(2)
            workers.assert_called_once()
            self.assertEqual([(c.kwargs['initial'], c.kwargs['total']) for c in bars.call_args_list],
                             [(2, 5), (5, 5)])

    def test_extending_limit_keeps_original_batch_members_but_emits_only_requested_rows(self):
        rows = list('abcde')
        partial = list(parallel_generate.plan_batches(rows, 3, 2))
        full = list(parallel_generate.plan_batches(rows, None, 2))
        self.assertEqual([members for members, _ in partial], [members for members, _ in full[:2]])
        self.assertEqual(partial, [(['a', 'b'], ['a', 'b']), (['c', 'd'], ['c'])])
        self.assertEqual([key for _, requested in full for key in requested], rows)
        self.assertEqual(full[-1], (['e'], ['e']))

    def test_workers_keep_scheduler_device_identifiers(self):
        for devices in (['4', '0'], ['GPU-abc', 'GPU-def'], ['MIG-abc', 'MIG-def']):
            with self.subTest(devices=devices), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices)), \
                 patch('torch.cuda.device_count', return_value=2):
                self.assertEqual(parallel_generate.visible_devices(2), devices)
                with self.assertRaisesRegex(ValueError, 'only 2 CUDA devices'):
                    parallel_generate.visible_devices(3)


if __name__ == '__main__':
    unittest.main()

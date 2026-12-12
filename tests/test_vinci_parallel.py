import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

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

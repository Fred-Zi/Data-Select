"""Run with the training environment: python -m unittest discover -s tests."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence

from scripts.dynamic_microbatch import DynamicMicrobatchTrainer, Seq2SeqTrainer, _EncodedRows


def collate(rows):
    return {
        'ids': [row['id'] for row in rows],
        'labels': pad_sequence([row['labels'] for row in rows], batch_first=True, padding_value=-100),
    }


class DynamicMicrobatchTests(unittest.TestCase):
    def test_budget_keeps_order_and_counts_targets_over_entire_update(self):
        trainer = object.__new__(DynamicMicrobatchTrainer)
        trainer.token_budget = 8
        trainer.data_collator = collate
        trainer.model_accepts_loss_kwargs = True
        trainer._loss_shifts_labels = True
        trainer.args = SimpleNamespace(average_tokens_across_devices=False, n_gpu=0)
        trainer.accelerator = SimpleNamespace()
        rows = [
            {'id': i, 'input_ids': [1] * length, 'labels': torch.tensor([-100] + [1] * (length - 1))}
            for i, length in enumerate([2, 4, 10, 2, 3])
        ]
        # The final, short logical batch must remain its own batch.
        iterator = iter([_EncodedRows(rows[:3]), _EncodedRows(rows[3:])])
        batches, num_items = trainer.get_batch_samples(iterator, 3, 'cpu')
        self.assertEqual([[b['ids'] for b in groups] for groups in batches], [[[0, 1], [2]], [[3, 4]]])
        self.assertEqual(num_items.item(), 16)
        self.assertEqual(trainer.get_batch_samples(iterator, 3, 'cpu'), ([], None))

    def test_physical_batches_share_denominator_and_only_last_may_sync(self):
        trainer = object.__new__(DynamicMicrobatchTrainer)
        sync_allowed = True

        @contextmanager
        def no_sync(model):
            nonlocal sync_allowed
            sync_allowed = False
            try:
                yield
            finally:
                sync_allowed = True

        trainer.accelerator = SimpleNamespace(no_sync=no_sync)
        calls = []

        def native_step(self, model, token_loss_sum, num_items_in_batch):
            calls.append((sync_allowed, num_items_in_batch))
            return torch.tensor(token_loss_sum / num_items_in_batch)

        with patch.object(Seq2SeqTrainer, 'training_step', native_step):
            loss = trainer.training_step(object(), [5, 7, 12], 16)
        self.assertEqual(calls, [(False, 16), (False, 16), (True, 16)])
        self.assertEqual(loss.item(), 1.5)

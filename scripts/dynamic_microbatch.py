"""Token-budgeted physical batches for the pinned ms-swift causal SFT trainer."""
import os
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice

import torch
import torch.distributed as dist
from swift.trainers import Seq2SeqTrainer, TrainerFactory
from swift.utils import get_logger


def microbatch_ranges(lengths, token_budget):
    """Group adjacent rows by their padded size. An oversized row runs alone."""
    start = 0
    longest = 0
    for index, length in enumerate(lengths):
        longest = max(longest, length)
        if index > start and longest * (index - start + 1) > token_budget:
            yield start, index
            start = index
            longest = length
    if start < len(lengths):
        yield start, len(lengths)


@dataclass
class _EncodedRows:
    # Swift's DataLoaderShard moves tensors nested in dicts/lists to the GPU.
    # Keep uncollated image and token data on the host until a fragment is used.
    rows: list


def _row_length(row):
    ids = row.get('input_ids')
    if ids is not None:
        return ids.shape[-1] if torch.is_tensor(ids) else len(ids)
    return row['inputs_embeds'].shape[-2]


class DynamicMicrobatchTrainer(Seq2SeqTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.token_budget = int(os.environ['DATA_SELECT_MICROBATCH_TOKENS'])
        if self.token_budget <= 0:
            raise ValueError('DATA_SELECT_MICROBATCH_TOKENS must be positive')
        get_logger().info(f'Dynamic microbatches: at most {self.args.per_device_train_batch_size} samples, '
                          f'{self.token_budget} padded tokens per GPU; oversized samples run alone.')

    def get_train_dataloader(self, skip_batches=0):
        # Keep the native sampler, its shuffle, last batch and resume cursor.
        # Use the original template collator for each group in get_batch_samples.
        collator = self.data_collator
        self.data_collator = _EncodedRows
        try:
            return super().get_train_dataloader(skip_batches=skip_batches)
        finally:
            self.data_collator = collator

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches = list(islice(epoch_iterator, num_batches))
        if not batches:
            return [], None

        # The Swift sampler gives each rank equally many rows per logical batch,
        # including the tail. Common boundaries keep DDP forwards in lockstep.
        lengths = [_row_length(row) for batch in batches for row in batch.rows]
        if dist.is_initialized() and dist.get_world_size() > 1:
            longest = torch.tensor(lengths, device=device, dtype=torch.long)
            dist.all_reduce(longest, op=dist.ReduceOp.MAX)
            lengths = longest.tolist()

        logical_batches = []
        physical_batches = []
        offset = 0
        for batch in batches:
            rows = batch.rows
            row_lengths = lengths[offset:offset + len(rows)]
            groups = [
                self.data_collator(rows[start:end])
                for start, end in microbatch_ranges(row_lengths, self.token_budget)
            ]
            logical_batches.append(groups)
            physical_batches.extend(groups)
            offset += len(rows)
            # Large image tensors are now carried by the collated fragments.
            # Release the original rows as this accumulation window is built.
            batch.rows = []

        # HF handles shifted labels, device-wide aggregation and loss scaling.
        # Count targets once for the whole optimizer update, regardless of splits.
        num_items = self._get_num_items_in_batch(physical_batches, device)
        if num_items is None:
            raise ValueError('Dynamic SFT needs a causal LM template with token-normalized training loss.')
        return logical_batches, num_items

    def training_step(self, model, inputs, num_items_in_batch=None):
        total_loss = 0
        for index, batch in enumerate(inputs):
            # The outer trainer controls synchronization across logical batches.
            # Within one logical batch only its final backward may synchronize.
            context = nullcontext() if index == len(inputs) - 1 else self.accelerator.no_sync(model)
            with context:
                total_loss += super().training_step(model, batch, num_items_in_batch)
        return total_loss

    def floating_point_ops(self, inputs):
        count = super().floating_point_ops
        return sum(count(batch) for batch in inputs)

    def _track_num_input_tokens(self, inputs):
        for batch in inputs:
            super()._track_num_input_tokens(batch)


TrainerFactory.TRAINER_MAPPING['causal_lm'] = f'{__name__}.DynamicMicrobatchTrainer'

"""Trade decoder recomputation for activation memory at measured, short sequence lengths."""
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import worker


def activate(budget, cutoff, extended_budget=0, extended_cutoff=0):
    original = worker.loss

    def run(entry, base):
        tokens = entry[0].input_ids.shape[1]
        layers = base.model.language_model.layers
        available = budget if tokens <= cutoff else extended_budget if tokens <= extended_cutoff else 0
        kept = min(len(layers), available // tokens)
        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i >= kept
        return original(entry, base)

    worker.loss = run


def pipeline_preparation():
    # A single producer owns all processor calls. Each sample is prepared exactly once.
    setup, unpack, prepare = worker.init, worker.unpack, worker.prep
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='icons-processor')
    pending = deque()
    remaining = iter(())
    processor = None

    def init(stage):
        nonlocal processor
        values = setup(stage)
        processor = values[0]
        return values

    def submit():
        item = next(remaining, None)
        if item is not None:
            _, row, data = item
            pending.append((row, pool.submit(prepare, row, data, processor)))

    def read_block(path):
        nonlocal remaining
        rows = list(unpack(path))
        assert not pending
        remaining = iter(rows)
        for _ in range(16):
            submit()
        return iter(rows)

    def prepared(row, data, p):
        expected, future = pending.popleft()
        assert row is expected and p is processor
        value = future.result()
        submit()
        return value

    worker.init, worker.unpack, worker.prep = init, read_block, prepared


def main(stage):
    config = Path('configs/activation_tuning.json')
    fallback = Path('logs') / (stage + '_activation_fallback.json')
    if stage in ('warm', 'final'):
        pipeline_preparation()
    if config.is_file() and not fallback.exists() and stage in ('warm', 'final', 'reference', 'features'):
        settings = json.loads(config.read_text())
        prior_mode = Path('logs') / (stage + '_prior_retention.json')
        if prior_mode.exists() and 'previous' in settings:
            settings = settings['previous']
        if settings['enabled']:
            activate(settings['token_layers'], settings['max_sequence'], settings.get('extended_token_layers',0), settings.get('extended_max_sequence',0))
            print('activation retention', settings, flush=True)
            try:
                worker.main(stage)
                return
            except torch.OutOfMemoryError:
                # The original worker restores the last committed optimizer/RNG state.
                # Feature extraction reopens its independently committed sample journal.
                if 'previous' in settings and not prior_mode.exists():
                    worker.atomic(prior_mode, {'stage': stage, 'settings': settings})
                    os.execv(sys.executable, [sys.executable, '-u', 'src/perf_worker.py', stage])
                worker.atomic(fallback, {'stage': stage, 'settings': settings})
                os.execv(sys.executable, [sys.executable, '-u', 'src/worker.py', stage])
    worker.main(stage)


if __name__ == '__main__':
    main(sys.argv[1])

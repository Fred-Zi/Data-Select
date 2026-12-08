from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import local

_state = local()


def processor():
    from inputs import AutoProcessor, proc
    if not hasattr(_state, 'processor'):
        clone = AutoProcessor.from_pretrained('models', local_files_only=True, use_fast=True)
        clone.image_processor.size = proc.image_processor.size.copy()
        _state.processor = clone
    return _state.processor


def ordered_map(function, items, workers):
    from itertools import islice
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = deque(pool.submit(function, item) for item in islice(items, workers * 2))
        while jobs:
            yield jobs.popleft().result()
            try:
                item = next(items)
            except StopIteration:
                continue
            jobs.append(pool.submit(function, item))

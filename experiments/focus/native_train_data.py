"""Frozen train IDs, original Arrow/Parquet rows, bounded RAM and no image copies."""
from bisect import bisect_right
from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from adapter import decode_image, image_placeholder_spans

ROOT = Path('/storage/zjs')
SPLIT = ROOT/'data/manifests/global_v2/frozen_20261030/split.sqlite'


class NativeRows(Dataset):
    def __init__(self, manifest):
        self.manifest = json.loads(Path(manifest).read_text())
        self.ids = np.load(self.manifest['ids'], mmap_mode='r')
        self.db = sqlite3.connect('file:'+str(SPLIT)+'?mode=ro', uri=True)
        self.readers = OrderedDict()
        self.groups = OrderedDict()

    def __len__(self):
        return len(self.ids)

    def _read(self, source, index, dataset):
        if source not in self.readers:
            if dataset == 'vinci':
                mapped = pa.memory_map(source, 'r')
                batches = list(pa.ipc.open_stream(mapped))
                starts = np.cumsum([0]+[len(b) for b in batches]).tolist()
                reader = (mapped, batches, starts)
            else:
                reader = pq.ParquetFile(source)
            self.readers[source] = reader
            while len(self.readers) > 2:
                _, old = self.readers.popitem(last=False)
                if isinstance(old, tuple):
                    old[0].close()
        self.readers.move_to_end(source)
        reader = self.readers[source]
        if dataset == 'vinci':
            _, batches, starts = reader
            group = bisect_right(starts, index)-1
            return batches[group].slice(index-starts[group], 1).to_pylist()[0]
        starts = np.cumsum([0]+[reader.metadata.row_group(i).num_rows
                               for i in range(reader.num_row_groups)]).tolist()
        group = bisect_right(starts, index)-1
        key = (source, group)
        if key not in self.groups:
            table = reader.read_row_group(group)
            self.groups[key] = table
            while len(self.groups) > 1 and (len(self.groups)>2 or
                  sum(t.nbytes for t in self.groups.values())>256*2**20):
                self.groups.popitem(last=False)
        self.groups.move_to_end(key)
        return self.groups[key].slice(index-starts[group], 1).to_pylist()[0]

    def __getitem__(self, index):
        sample_id = int(self.ids[int(index)])
        meta = self.db.execute('SELECT record_key,dataset,source,row_index,image_count,'
                              'full_tokens,prefill_tokens,split,training_eligible '
                              'FROM samples WHERE id=?', (sample_id,)).fetchone()
        key, dataset, source, row, count, full, pre, split, eligible = meta
        assert split == 'train' and eligible == 1 and dataset == self.manifest['dataset']
        record = self._read(source, row, dataset)
        if dataset == 'vinci':
            messages = [dict(role='user', content=record['user_content']),
                        dict(role='assistant', content=record['assistant_content'])]
            images = [record['image']] if record.get('image') else []
        else:
            messages = record['messages']
            images = record.get('images') or []
        assert len(images) == count and messages[-1]['role'] == 'assistant'
        image_placeholder_spans(messages[:-1], count)
        return dict(messages=deepcopy(messages), images=[decode_image(im) for im in images],
                    _expected=dict(key=key, full=full, pre=pre, images=count))


class EncodedRows(Dataset):
    def __init__(self, rows, template):
        self.rows, self.template = rows, template

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from image_budget import verify
        row = self.rows[index]
        expected = row.pop('_expected')
        encoded = self.template.encode(row, return_length=True)
        ids = np.asarray(encoded['input_ids'])
        labels = np.asarray(encoded['labels'])
        active = np.flatnonzero(labels != -100)
        assert len(ids) == expected['full'], (expected['key'], 'frozen length mismatch',len(ids),expected['full'])
        assert len(active)>0 and active[0] == expected['pre'], (expected['key'],'supervision boundary')
        assert np.array_equal(ids[active], labels[active])
        assert len(verify(encoded)) == expected['images']
        return encoded

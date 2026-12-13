"""Read the frozen native rows for TIVE and ICONS from one relocated data tree."""
import bisect
import fcntl
import hashlib
import itertools
import json
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path


def dataset_dir(root, repo, revision):
    """Resolve a dataset parent, flat Parquet directory, or a pinned HF snapshot."""
    name = repo.split('/')[-1]
    cache_name = 'datasets--' + repo.replace('/', '--')
    if root.name == cache_name or (root / 'snapshots').is_dir():
        return root / 'snapshots' / revision
    if (root / cache_name).is_dir() or root.name == 'hub':
        return root / cache_name / 'snapshots' / revision
    if root.name in (name, revision) or (not (root / name).is_dir() and any(root.glob('*.parquet'))):
        return root
    return root / name


class NativeRows:
    def __init__(self, data_root, sources):
        self.data = Path(data_root) if data_root is not None else None
        self.sources = sources
        manifests = self.data / 'manifests' / 'vinci' if self.data is not None else None
        historical = manifests is not None and (manifests / 'source_partitions.json').is_file() and (
            self.data / 'VinciCoder-1.6M-SFT/train/data-00000-of-00160.arrow').is_file()
        self.public = not historical
        if historical:
            info = json.loads((manifests / 'source_partitions.json').read_bytes())
            self.rows = {p.name.removesuffix('.complete.json'): json.loads(p.read_bytes())['rows']
                         for p in sorted((manifests / 'files').glob('data-*.complete.json'))}
            self.repairs = json.loads((manifests / 'source_overrides.json').read_bytes())
        else:
            public = json.loads(Path(__file__).with_name('public_sources.json').read_bytes())
            if sources != public['sources']:
                raise ValueError('Unexpected public dataset revisions for the resumed pool')
            info = public['vinci_partitions']
            self.rows = {Path(k).stem: v for k, v in sorted(public['vinci_arrow_rows'].items())}
            self.shards = {(s['pool'], s['shard_path']): s for s in public['shards']}
            if self.data is not None:
                self.cache = Path(os.environ.get('DATA_SELECT_CACHE_DIR', self.data / '.selection-cache')).expanduser().resolve()
        if list(sources['vinci']) != [info['repo'], info['revision']]:
            raise ValueError('Vinci source partition revision differs from the frozen pool')
        self.partitions = info['partitions']
        self.stops = [p['global_stop'] for p in self.partitions]
        self.starts = {}
        start = 0
        for stem, count in self.rows.items():
            self.starts[stem] = start
            start += count
        if start != self.stops[-1]:
            raise ValueError('Incomplete historical Arrow shard row-count metadata')
        self.verified = {}
        self.vinci_dbs = {}
        self.indexes = {}
        self.arrow = lru_cache(maxsize=3)(self._arrow)
        self.parquet = lru_cache(maxsize=8)(self._parquet)
        self.group = lru_cache(maxsize=1)(self._group)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for db in [*self.indexes.values(), *self.vinci_dbs.values()]:
            db.close()
        self.indexes.clear()
        self.group.cache_clear()
        self.parquet.cache_clear()
        self.arrow.cache_clear()

    def coordinate(self, filename, pos, key):
        if Path(filename).name != filename or not filename.endswith('.sqlite') or pos < 0:
            raise ValueError(f'Invalid catalog location {filename}:{pos}')
        pool, stem = filename[:-7].split('_', 1)
        if pool == 'janus':
            shard, row = f'data/{stem}.parquet', pos
        elif pool == 'vinci' and stem in self.starts and pos < self.rows[stem]:
            ordinal = self.starts[stem] + pos
            partition = self.partitions[bisect.bisect_right(self.stops, ordinal)]
            shard, row = partition['file'], ordinal - partition['global_start']
        else:
            raise ValueError(f'Unknown catalog location {filename}:{pos}')
        encoded = json.dumps([*self.sources[pool], shard, row], separators=(',', ':')).encode()
        if hashlib.sha256(encoded).digest() != key:
            raise ValueError(f'{filename}:{pos}: frozen record key mismatch')
        return pool, shard, row

    def _arrow(self, stem):
        import pyarrow as pa
        name = stem + '.arrow'
        raw = self.data / 'VinciCoder-1.6M-SFT' / 'train' / name
        if name in self.repairs:
            repaired = self.data / 'selection_v2_repairs' / 'vinci' / 'range_recovery' / name
            if repaired.is_file():
                raw = repaired
        mapped = pa.memory_map(str(raw), 'r')
        table = pa.ipc.open_stream(mapped).read_all()
        if len(table) != self.rows[stem]:
            raise ValueError(f'{raw}: got {len(table)} rows, expected {self.rows[stem]}; check repaired Arrow shard')
        return table

    def _public_path(self, pool, shard):
        key = (pool, shard)
        if key in self.verified:
            return self.verified[key]
        source = self.shards[key]
        path = dataset_dir(self.data, *self.sources[pool]) / shard
        self.cache.mkdir(parents=True, exist_ok=True)
        marker = self.cache / (source['sha256'] + '.verified.json')
        with marker.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stat = path.stat()
            identity = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            if stat.st_size != source['size']:
                raise ValueError(f'{path}: incomplete public shard (size mismatch)')
            if not marker.is_file() or json.loads(marker.read_bytes()) != identity:
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != source['sha256']:
                        raise ValueError(f'{path}: public shard SHA-256 mismatch')
                temp = marker.with_suffix('.tmp')
                temp.write_text(json.dumps(identity))
                os.replace(temp, marker)
        self.verified[key] = path
        return path

    def _public_vinci(self, shard, pos):
        import pyarrow.parquet as pq
        if shard not in self.vinci_dbs:
            raw = self._public_path('vinci', shard)
            spec = self.shards['vinci', shard]
            # Some public Vinci shards store the whole file in one enormous row group.
            # Build a bounded-memory random-access index once, shared across both methods.
            target = self.cache / (spec['sha256'] + '.vinci-v1.sqlite')
            with target.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not target.exists():
                    print(f'Indexing {raw.name} for random access in {self.cache}', flush=True)
                    temp = target.with_suffix('.building')
                    temp.unlink(missing_ok=True)
                    db = sqlite3.connect(temp)
                    try:
                        db.execute('pragma journal_mode=off')
                        db.execute('create table records(pos integer primary key, prompt text, answer text, image blob)')
                        count = 0
                        for batch in pq.ParquetFile(raw).iter_batches(batch_size=32, use_threads=False,
                                columns=['user_content', 'assistant_content', 'image']):
                            rows = batch.to_pylist()
                            db.executemany('insert into records values (?,?,?,?)',
                                ((i, r['user_content'], r['assistant_content'], r['image'])
                                 for i, r in enumerate(rows, count)))
                            count += len(rows)
                        if count != spec['nrows']:
                            raise ValueError(f'{raw}: got {count} rows, expected {spec["nrows"]}')
                        db.commit()
                    finally:
                        db.close()
                    os.replace(temp, target)
            self.vinci_dbs[shard] = sqlite3.connect(target.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
        record = self.vinci_dbs[shard].execute('select prompt,answer,image from records where pos=?', (pos,)).fetchone()
        if record is None:
            raise ValueError(f'{shard}:{pos}: missing public Vinci row')
        return dict(user_content=record[0], assistant_content=record[1], image=record[2])

    def _parquet(self, shard):
        import pyarrow.parquet as pq
        path = self._public_path('janus', shard) if self.public else self.data / 'JanusCode-800K' / shard
        source = pq.ParquetFile(path)
        stops = list(itertools.accumulate(source.metadata.row_group(i).num_rows for i in range(source.num_row_groups)))
        return source, stops

    def _group(self, shard, group):
        source, _ = self.parquet(shard)
        return source.read_row_group(group, columns=['category', 'images', 'messages'], use_threads=False)

    def read(self, filename, pos, key, task):
        pool, shard, row_index = self.coordinate(filename, pos, key)
        stem = filename[:-7].split('_', 1)[1]
        if pool == 'vinci':
            record = (self._public_vinci(shard, row_index) if self.public
                      else self.arrow(stem).slice(pos, 1).to_pylist()[0])
            messages = [dict(role='user', content=record['user_content']),
                        dict(role='assistant', content=record['assistant_content'])]
            image = record['image']
            native_task = Path(shard).stem
        else:
            _, stops = self.parquet(shard)
            group = bisect.bisect_right(stops, pos)
            offset = pos - (stops[group - 1] if group else 0)
            record = self.group(shard, group).slice(offset, 1).to_pylist()[0]
            native_task = record['category']
            messages = record['messages']
            (im,) = record['images']
            image = im['bytes']
        expected_task = task.removeprefix(pool + '/')
        if (expected_task.replace('-', '_') != native_task.replace('-', '_')
                or not image or not messages or messages[-1]['role'] != 'assistant'):
            raise ValueError(f'{filename}:{pos}: unexpected task or missing image/assistant')
        if not self.public:
            self._check_index(filename, pool, stem, pos, messages, image)
        return dict(key=key.hex(), messages=messages, pool=pool, task=expected_task,
                    shard=shard, row=row_index), image

    def _check_index(self, filename, pool, stem, pos, messages, image):
        if filename not in self.indexes:
            path = self.data / 'manifests' / pool / 'files' / f'{stem}.sqlite'
            self.indexes[filename] = sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
        witness = self.indexes[filename].execute(
            'select code_hash,images_json from records where row_index=?', (pos,)).fetchone()
        answer = messages[-1]['content'].replace('\r\n', '\n').strip()
        fence = re.fullmatch(r'\x60{3}[^\n]*\n(.*?)\n?\x60{3}', answer, re.S)
        code = (fence[1] if fence else answer).strip().encode()
        images = json.loads(witness[1]) if witness else []
        if (len(images) != 1 or hashlib.sha256(image).hexdigest() != images[0]['sha256']
                or hashlib.sha256(code).hexdigest() != witness[0]):
            raise ValueError(f'{filename}:{pos}: image or final assistant content differs from the source index')

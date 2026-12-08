"""Read pinned Vinci data through interchangeable public HTTPS transports."""
import argparse
import contextlib
import fcntl
import io
import json
import os
import pathlib
import sys
import time
from urllib.parse import urlsplit

import requests

import prism_data as data


CONFIG_PATH = data.ROOT / 'configs/fullscale/vinci_mirrors.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
SPEC = data.LOCK['VinciCoder']
PREFIX = f"/datasets/{SPEC['repo']}/resolve/{SPEC['revision']}/"
OBJECTS = {PREFIX + o['path']: o['size'] for o in SPEC['parquet_object_lock']['parquet_objects']}
ORIGINAL_OPEN = data.chunked_open


class RangeUnavailable(OSError):
    pass


class PinnedRangeFile(io.RawIOBase):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.size = OBJECTS[path]
        self.position = 0
        self.session = requests.Session()
        self.session.trust_env = False
        self.endpoint_index = 0
        self.cooldowns = {}

    def close(self):
        self.session.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = bases[whence] + offset
        if position < 0:
            raise ValueError('seek before file start')
        self.position = position
        return position

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        size = available if size < 0 else min(size, available)
        original = self.position
        result = []
        try:
            while size:
                length = min(size, CONFIG['max_range_bytes'])
                result.append(self._read_range(self.position, self.position + length - 1))
                self.position += length
                size -= length
        except RangeUnavailable:
            self.position = original
            raise
        return b''.join(result)

    def readinto(self, buffer):
        value = self.read(len(buffer))
        buffer[:len(value)] = value
        return len(value)

    def _read_range(self, start, end):
        errors = []
        endpoints = CONFIG['endpoints']
        for offset in range(len(endpoints)):
            index = (self.endpoint_index + offset) % len(endpoints)
            endpoint = endpoints[index]
            if time.monotonic() < self.cooldowns.get(endpoint, 0):
                continue
            for attempt in range(CONFIG['attempts_per_endpoint']):
                try:
                    headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
                    timeout = (CONFIG['connect_timeout_seconds'], CONFIG['read_timeout_seconds'])
                    with self.session.get(endpoint + self.path, headers=headers, timeout=timeout, stream=True) as response:
                        if response.status_code == 429:
                            retry = response.headers.get('Retry-After', '')
                            self.cooldowns[endpoint] = time.monotonic() + (int(retry) if retry.isdigit() else 300)
                            errors.append(f'{endpoint}:429')
                            break
                        expected = f'bytes {start}-{end}/{self.size}'
                        if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                            errors.append(f'{endpoint}:HTTP {response.status_code}/range mismatch')
                        else:
                            length = end - start + 1
                            body = bytearray()
                            for chunk in response.iter_content(chunk_size=min(256*1024, length)):
                                body.extend(chunk)
                                if len(body) > length:
                                    break
                            if len(body) == length:
                                self.endpoint_index = index
                                return bytes(body)
                            errors.append(f'{endpoint}:incorrect body length')
                except requests.RequestException as exc:
                    errors.append(f'{endpoint}:{type(exc).__name__}')
                if attempt + 1 < CONFIG['attempts_per_endpoint']:
                    time.sleep(2)
            self.cooldowns[endpoint] = max(self.cooldowns.get(endpoint, 0), time.monotonic() + 30)
        raise RangeUnavailable(f'{self.path} bytes {start}-{end}: {", ".join(errors) or "endpoint cooldown"}')


@contextlib.contextmanager
def open_pinned(url, **kwargs):
    path = urlsplit(url).path
    if path in OBJECTS:
        with PinnedRangeFile(path) as file:
            yield file
    else:
        with ORIGINAL_OPEN(url, **kwargs) as file:
            yield file


def probe(shards):
    import pyarrow.parquet as pq

    output = []
    for shard in shards:
        path = PREFIX + data.INPUTS[shard]['shard']
        with PinnedRangeFile(path) as file:
            assert file.read(4) == b'PAR1'
            parquet = pq.ParquetFile(file)
            assert parquet.metadata.num_rows == data.INPUTS[shard]['N']
            output.append({'shard': shard, 'file': data.INPUTS[shard]['shard'], 'bytes': file.size,
                           'rows': parquet.metadata.num_rows, 'endpoint': CONFIG['endpoints'][file.endpoint_index]})
    return output


def features():
    import torch
    from prism_features import Extractor, extract

    assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.manual_seed(data.CFG['seed'])
    model = None
    stride = 4 * data.CFG['feature_dim']
    blocked = {}
    queue = [(s, data.shard_ids(s, images_only=True)) for s in range(len(data.INPUTS))]
    queue.sort(key=lambda x: (data.INPUTS[x[0]]['source'], len(x[1]), x[0]))
    for shard, ids in queue:
        vec, _ = data.feature_paths(shard)
        if not len(ids) or (vec.exists() and vec.stat().st_size == len(ids) * stride):
            continue
        with (data.LOG / f'shard_{shard:02}.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if vec.exists() and vec.stat().st_size == len(ids) * stride:
                continue
            if model is None:
                model = Extractor()
            try:
                extract(model, shard, ids)
            except RangeUnavailable as exc:
                blocked[shard] = str(exc)
                print('SHARD_TRANSPORT_BLOCKED', shard, exc, flush=True)
    return 75 if blocked else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('probe', 'features', 'stage'))
    parser.add_argument('inputs', nargs='*')
    args = parser.parse_args()
    data.verify_frozen()
    data.SCRATCH.mkdir(parents=True, exist_ok=True)
    data.chunked_open = open_pinned
    if args.action == 'probe':
        result = probe([int(x) for x in args.inputs])
        data.dump(data.LOG / 'vinci_mirror_probe.json', {'parquet': result, 'config_sha256': data.sha_file(CONFIG_PATH)})
        for row in result:
            print(json.dumps(row), flush=True)
    elif args.action == 'features':
        sys.exit(features())
    else:
        from prism_sft_data import stage
        try:
            stage(*args.inputs)
        except RangeUnavailable as exc:
            print('STAGE_TRANSPORT_BLOCKED', exc, flush=True)
            sys.exit(75)


if __name__ == '__main__':
    main()

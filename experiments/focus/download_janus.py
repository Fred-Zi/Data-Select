"""Download one pinned public snapshot, one copy, bounded concurrency."""
import json
import os
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import time
from urllib.request import urlopen, Request

from runtime import atomic_json, update_protocol

REPO = 'QiushiSun/JanusCode-800K'
DEST = Path('/storage/zjs/data/JanusCode-800K')
REPORT = Path('/storage/zjs/res/selection_v2/reports/janus_download.json')


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    lock_path = DEST / 'snapshot.json'
    if lock_path.exists():
        metadata = json.loads(lock_path.read_text())
    else:
        with urlopen('https://huggingface.co/api/datasets/' + REPO, timeout=60) as stream:
            info = json.load(stream)
        metadata = dict(repo=REPO, revision=info['sha'], files=[
            s['rfilename'] for s in info['siblings']
            if s['rfilename'].endswith(('.parquet', '.md', '.json'))])
        atomic_json(lock_path, metadata)
    update_protocol('dataset_revisions', {'janus': metadata['revision']})
    atomic_json(REPORT, dict(state='downloading', **metadata, started_at=time.time()))
    print(json.dumps(metadata), flush=True)
    if shutil.disk_usage(DEST).free < 110 * 1024**3:
        raise RuntimeError('Need >=110GiB free for Janus snapshot and reserve')
    with urlopen('https://huggingface.co/api/datasets/' + REPO + '/tree/' + metadata['revision'] + '/data', timeout=60) as response:
        tree = json.load(response)
    file_metadata = {item['path']: item for item in tree}
    def fetch(filename):
        target = DEST / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = file_metadata.get(filename, {})
        expected_size = expected.get('size')
        expected_hash = expected.get('lfs', {}).get('oid')
        def verify():
            if not target.exists() or (expected_size is not None and target.stat().st_size != expected_size):
                return False
            if expected_hash:
                digest = hashlib.sha256()
                with target.open('rb') as source:
                    while chunk := source.read(4*1024*1024):
                        digest.update(chunk)
                if digest.hexdigest() != expected_hash:
                    raise RuntimeError('Pinned LFS checksum mismatch: ' + filename)
            return True
        if verify():
            return dict(file=filename, bytes=target.stat().st_size, verified=True)
        partial = target.with_suffix(target.suffix + '.partial')
        for attempt in range(12):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                url = 'https://huggingface.co/datasets/' + REPO + '/resolve/' + metadata['revision'] + '/' + filename + '?download=true&resume_offset=' + str(offset)
                headers = {'Range':'bytes=' + str(offset) + '-'} if offset else {}
                with urlopen(Request(url, headers=headers), timeout=60) as response:
                    if offset and response.status != 206:
                        offset = 0
                    with partial.open('ab' if offset else 'wb') as dest:
                        total = offset
                        logged = total
                        while chunk := response.read(1024*1024):
                            if shutil.disk_usage(DEST).free < 100*1024**3:
                                raise RuntimeError('Disk reserve reached')
                            dest.write(chunk)
                            total += len(chunk)
                            if total-logged >= 128*1024*1024:
                                print(json.dumps(dict(file=filename, bytes=total, expected_size=expected_size)), flush=True)
                                logged = total
                if expected_size is not None and partial.stat().st_size != expected_size:
                    raise RuntimeError('Incomplete HTTP body: ' + filename)
                partial.replace(target)
                if not verify():
                    raise RuntimeError('Download verification failed: ' + filename)
                return dict(file=filename, bytes=target.stat().st_size, verified=True)
            except Exception as exc:
                print(json.dumps(dict(file=filename, attempt=attempt+1, error=str(exc)[:240])), flush=True)
                if attempt == 11:
                    raise
                time.sleep(min(30, 2**attempt))
    # Finish small task files early; the main full snapshot is never subsampled.
    filenames = sorted(metadata['files'], key=lambda f: file_metadata.get(f, {}).get('size', 0))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, filename) for filename in filenames]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)
    for filename in metadata['files']:
        if not (DEST / filename).is_file():
            raise RuntimeError('Missing snapshot file: ' + filename)
    atomic_json(REPORT, dict(state='downloaded', **metadata, finished_at=time.time(),
                            bytes=sum((DEST / f).stat().st_size for f in metadata['files'])))


if __name__ == '__main__':
    main()

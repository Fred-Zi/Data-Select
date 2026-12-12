#!/usr/bin/env python3
"""Freeze a live TH4090 feature run, transfer its immutable inputs, and verify the copy."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile

FORMAT = 1
SOURCE_DIRS = {'tive': 'tive_autodl', 'icons': 'icons_autodl', 'data': 'data',
               'model': 'modelhub/Qwen3-VL-8B-Instruct'}
MANIFEST = 'selection-snapshot.json'


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def file_stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def check_db(path):
    if path.suffix == '.sqlite':
        for ext in ('-wal', '-journal'):
            sidecar = Path(str(path) + ext)
            if sidecar.exists() and sidecar.stat().st_size:
                raise ValueError(f'Uncommitted SQLite sidecar at {sidecar}; use a consistent database backup.')


def relative_name(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or str(path) != name or name == '.' or '\0' in name:
        raise ValueError(f'Invalid relative path {name!r}')
    return name


def method_files(root, method):
    # The old controller atomically publishes progress only AFTER the block hash
    # has matched its GPU receipt. Files above this fence may still be arriving.
    progress = read_json(root / 'progress.json')
    plan = read_json(root / 'manifests/plan.json')
    if progress.get('stage') != 'features':
        raise ValueError(f'{method}: expected a feature-stage snapshot, found {progress.get("stage")!r}')
    blocks, count, total = (progress[k] for k in ('committed_blocks', 'committed_rows', 'target'))
    if not (total == plan['N'] and progress['total_blocks'] == math.ceil(total / 128)
            and 0 <= blocks <= progress['total_blocks'] and count == min(128 * blocks, total)):
        raise ValueError(f'{method}: inconsistent feature progress vs. frozen plan')
    names = ['environment.lock', 'source_lock.json', 'configs/base_lock.json', 'configs/run.json',
             'manifests/plan.json', 'manifests/catalog.sqlite', 'manifests/warm.npy', 'manifests/dev.npy',
             'manifests/features.npy', 'adapters/warm/adapter_model.safetensors', 'adapters/warm/adapter_config.json']
    if method == 'icons':
        names.extend('manifests/' + name for name in (
            'design.sqlite', 'pool.json', 'references.json', 'independent_dev.json', 'reference.npy',
            'reference_vectors.npy', 'reference_means.npy', 'matched_public_rows.tsv.gz'))
        names.extend(str(p.relative_to(root)) for p in sorted((root / 'configs').glob('*tuning*.json')))
        names.extend(str(p.relative_to(root)) for p in sorted((root / 'configs').glob('performance_lock*.json')))
    for stage in (('warm', 'reference') if method == 'icons' else ('warm',)):
        name = f'results/{stage}/done.json'
        receipt = read_json(root / name)
        expected = plan.get('warm') if stage == 'warm' else plan['reference']
        if (receipt.get('order'), receipt.get('n'), receipt.get('blocks')) != (
                plan['orders'][stage], expected, math.ceil(expected / 128)):
            raise ValueError(f'{method}: invalid completion receipt {name}')
        names.append(name)
        ext = 'json' if stage == 'warm' else 'npz'
        names.extend(f'results/{stage}/{i:06}.{ext}' for i in range(receipt['blocks']))
    names.extend(f'results/features/{i:06}.npz' for i in range(blocks))
    return names, {'blocks': blocks, 'rows': count, 'total_rows': total}


def raw_files(root):
    names = ['manifests/vinci/source_partitions.json', 'manifests/vinci/source_overrides.json']
    for source, pattern, count, directory in [
            ('vinci', '*.arrow', 160, 'VinciCoder-1.6M-SFT/train'),
            ('janus', '*.parquet', 22, 'JanusCode-800K/data')]:
        shards = sorted((root / directory).glob(pattern))
        if len(shards) != count:
            raise ValueError(f'{directory}: expected {count} frozen source shards, found {len(shards)}')
        for shard in shards:
            names.extend([str(shard.relative_to(root)), f'manifests/{source}/files/{shard.stem}.sqlite',
                          f'manifests/{source}/files/{shard.stem}.complete.json'])
    for filename, repair in read_json(root / names[1]).items():
        relative_name(filename)
        if Path(filename).name != filename:
            raise ValueError(f'Invalid repaired shard name: {filename}')
        names.append('selection_v2_repairs/vinci/range_recovery/' + filename)
    return names


def parse_snapshot(payload):
    snapshot = json.loads(payload)
    if snapshot.get('format') != FORMAT or not snapshot.get('files'):
        raise ValueError('Unrecognized or empty selection snapshot')
    for group, entries in snapshot['files'].items():
        if group not in SOURCE_DIRS or not entries:
            raise ValueError(f'Invalid snapshot group: {group}')
        for name, item in entries.items():
            relative_name(name)
            if not re.fullmatch('[0-9a-f]{64}', item['sha256']):
                raise ValueError(f'Invalid SHA-256 for {group}/{name}')
    return snapshot


def freeze(args):
    root = args.source_root.resolve()
    old = parse_snapshot(args.reuse.read_bytes())['files'] if args.reuse else {}
    files, progress, wanted = {}, {}, {}
    for method in dict.fromkeys(args.methods):
        wanted[method], progress[method] = method_files(root / SOURCE_DIRS[method], method)
    if args.include_data:
        wanted['data'] = raw_files(root / 'data')
    if args.include_model:
        lock = read_json(root / SOURCE_DIRS[args.methods[0]] / 'configs/base_lock.json')
        wanted['model'] = [row['path'] for row in lock]
    for group, names in wanted.items():
        base = root / SOURCE_DIRS[group]
        entries = files[group] = {}
        for name in sorted(set(names)):
            path = base / relative_name(name)
            if not path.is_file():
                raise ValueError(f'Missing frozen input: {path}')
            check_db(path)
            stamp = file_stamp(path)
            prior = old.get(group, {}).get(name, {})
            sha = prior['sha256'] if prior.get('stamp') == stamp else digest(path)
            if file_stamp(path) != stamp:
                raise ValueError(f'Source changed while freezing: {path}; retry freeze')
            entries[name] = {'size': stamp[2], 'sha256': sha, 'stamp': stamp}
        print(f'{group}: {len(entries)} files, {sum(e["size"] for e in entries.values()) / 2**30:.2f} GiB', flush=True)
    for method in progress:
        base, entries = root / SOURCE_DIRS[method], files[method]
        plan = read_json(base / 'manifests/plan.json')
        expected = {f'manifests/{stage}.npy': sha for stage, sha in plan['orders'].items()}
        expected['adapters/warm/adapter_model.safetensors'] = read_json(base / 'results/warm/done.json')['adapter']
        if method == 'tive':
            expected['manifests/catalog.sqlite'] = plan['catalog_sha256']
        if any(entries[name]['sha256'] != sha for name, sha in expected.items()):
            raise ValueError(f'{method}: source does not match the published training order or warm checkpoint')
    if args.include_data:
        overrides = read_json(root / 'data/manifests/vinci/source_overrides.json')
        for filename, item in overrides.items():
            if files['data']['selection_v2_repairs/vinci/range_recovery/' + filename]['sha256'] != item['sha256']:
                raise ValueError(f'Wrong repaired Vinci shard: {filename}')
    if args.include_model and any(files['model'][row['path']]['sha256'] != row['sha256'] for row in lock):
        raise ValueError('Shared base model differs from configs/base_lock.json')
    snapshot = {'format': FORMAT, 'progress': progress, 'files': files}
    write_atomic(args.manifest, (json.dumps(snapshot, sort_keys=True, indent=2) + '\n').encode())
    print(f'Frozen {args.manifest}: {progress}')


def verify(snapshot, dest):
    for group, entries in snapshot['files'].items():
        for name, item in entries.items():
            path = dest / group / name
            check_db(path)
            if not path.is_file() or path.stat().st_size != item['size'] or digest(path) != item['sha256']:
                raise ValueError(f'Failed SHA-256/size check: {path}')
        print(f'{group}: verified {len(entries)} files', flush=True)


def transfer(args):
    payload = args.manifest.read_bytes()
    snapshot = parse_snapshot(payload)
    host, dest = args.host, args.dest
    if host and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_@.\-]*', host):
        raise ValueError('Use an SSH config host alias or user@hostname for --host.')
    if not Path(dest).is_absolute() or '\n' in dest:
        raise ValueError('--dest must be an absolute path on the destination machine.')
    if host:
        subprocess.run(['ssh', host, 'mkdir -p -- ' + shlex.quote(dest)], check=True)
    else:
        Path(dest).mkdir(parents=True, exist_ok=True)
    prefix = host + ':' if host else ''
    for group, entries in snapshot['files'].items():
        base = args.source_root.resolve() / SOURCE_DIRS[group]
        for name, item in entries.items():
            if file_stamp(base / name) != item.get('stamp') and digest(base / name) != item['sha256']:
                raise ValueError(f'Frozen source changed: {base / name}; create a new snapshot.')
        cmd = ['rsync', '-rt', '-s', '--ignore-existing', '--partial-dir=.selection-incoming',
               '--from0', '--files-from=-', '--', str(base) + '/', prefix + dest + '/' + group + '/']
        subprocess.run(cmd, input=b''.join(os.fsencode(s) + b'\0' for s in entries), check=True)
    # Ship the index with a content-addressed name. Publish the active manifest
    # atomically only after a destination-side SHA-256 check of every entry.
    filename = '.selection-index-' + hashlib.sha256(payload).hexdigest() + '.json'
    if host:
        with tempfile.NamedTemporaryFile() as frozen:
            frozen.write(payload)
            frozen.flush()
            subprocess.run(['rsync', '-ts', '--', frozen.name, prefix + dest + '/' + filename], check=True)
        cmd = ['python3', '-', 'verify', '--state-root', dest, '--manifest', dest + '/' + filename, '--publish']
        subprocess.run(['ssh', host, shlex.join(cmd)], input=Path(__file__).read_bytes(), check=True)
    else:
        verify(snapshot, Path(dest))
        write_atomic(Path(dest) / MANIFEST, payload)
    print(f'Verified transfer to {prefix}{dest}', flush=True)


def restore_file(tar, member, item, path):
    if member.size != item['size']:
        raise ValueError(f'Wrong archive size for {member.name}')
    if path.is_symlink() or (path.exists() and
            (not path.is_file() or path.stat().st_size != item['size'] or digest(path) != item['sha256'])):
        raise ValueError(f'Existing destination differs from the snapshot: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    checksum = hashlib.sha256()
    try:
        if not path.exists():
            tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        with tar.extractfile(member) as source:
            while chunk := source.read(1024 * 1024):
                checksum.update(chunk)
                if tmp is not None:
                    tmp.write(chunk)
        if checksum.hexdigest() != item['sha256']:
            raise ValueError(f'Wrong archive SHA-256 for {member.name}')
        if tmp is not None:
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            # Publish without replacing a result created by another process.
            os.link(tmp.name, path)
    finally:
        if tmp is not None:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)


def restore(args):
    snapshot = parse_snapshot((args.checkpoint_dir / 'selection-state.json').read_bytes())
    state = args.state_root.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.selection-restore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = state / MANIFEST
        published = parse_snapshot(active.read_bytes()) if active.is_file() else {
            'format': FORMAT, 'files': {}, 'progress': {}}
        for method in dict.fromkeys(args.methods):
            entries = snapshot['files'][method]
            parts = sorted((args.checkpoint_dir / method).glob('part-*.tar.gz'))
            if not parts:
                raise ValueError(f'No archives for {method}. Run git lfs pull in the migration branch.')
            seen = set()
            for part in parts:
                with part.open('rb') as handle:
                    if handle.read(42).startswith(b'version https://git-lfs.github.com/spec/v1'):
                        raise ValueError(f'{part} is an LFS pointer. Run git lfs pull and retry.')
                with tarfile.open(part, 'r|gz') as tar:
                    for member in tar:
                        name = relative_name(member.name)
                        if not member.isreg() or name not in entries or name in seen:
                            raise ValueError(f'Unexpected, repeated, or non-regular archive member: {method}/{name}')
                        path = state / method / name
                        if path.parent.resolve() != path.parent:
                            raise ValueError(f'Snapshot destination contains a symlink: {path.parent}')
                        restore_file(tar, member, entries[name], path)
                        seen.add(name)
            missing = entries.keys() - seen
            if missing:
                raise ValueError(f'{method}: missing {len(missing)} snapshot files, including {min(missing)}')
            published['files'][method] = entries
            published['progress'][method] = snapshot['progress'][method]
            print(f'{method}: restored and verified {len(seen)} files; {snapshot["progress"][method]}', flush=True)
        write_atomic(active, (json.dumps(published, sort_keys=True, indent=2) + '\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('restore', help='Restore checked-out Git LFS progress archives into a local state directory.')
    p.add_argument('--state-root', type=Path, required=True)
    p.add_argument('--methods', choices=('tive', 'icons'), nargs='+', default=['tive', 'icons'])
    p.add_argument('--checkpoint-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'checkpoints')
    p = sub.add_parser('freeze', help='Pin the committed source progress without copying data.')
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--methods', choices=('tive', 'icons'), nargs='+', default=['tive', 'icons'])
    p.add_argument('--include-data', action='store_true')
    p.add_argument('--include-model', action='store_true')
    p.add_argument('--reuse', type=Path, help='Reuse SHA-256 for files whose source stat identity is unchanged.')
    p = sub.add_parser('transfer', help='Copy missing files with rsync, then verify at the destination.')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--dest', required=True)
    p.add_argument('--host', help='SSH host alias or user@hostname. Omit for a local destination.')
    p = sub.add_parser('verify', help='Recheck every destination file in a frozen snapshot.')
    p.add_argument('--state-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--publish', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == 'restore':
        restore(args)
    elif args.action == 'freeze':
        freeze(args)
    elif args.action == 'transfer':
        transfer(args)
    else:
        path = args.manifest or args.state_root / MANIFEST
        payload = path.read_bytes()
        verify(parse_snapshot(payload), args.state_root)
        if args.publish:
            write_atomic(args.state_root / MANIFEST, payload)


if __name__ == '__main__':
    try:
        main()
    except (OSError, EOFError, tarfile.TarError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Migration failed: {exc}')

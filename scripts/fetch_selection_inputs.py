#!/usr/bin/env python3
"""Fetch or verify the public dataset shards and original Qwen3-VL base used for selection."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

METADATA = Path(__file__).resolve().parents[1] / 'experiments'
sys.path.insert(0, str(METADATA))
from native_rows import dataset_dir


def fetch(root, repo_id, revision, name, size, sha256, repo_type, verify_only):
    path = root / name
    if not path.is_file():
        if verify_only:
            raise FileNotFoundError(f'Missing {path}')
        from huggingface_hub import hf_hub_download

        print(f'Downloading {repo_id}/{name}', flush=True)
        if (repo_type == 'dataset' and root.parent.name == 'snapshots'
                and root.parent.parent.name == 'datasets--' + repo_id.replace('/', '--')):
            hf_hub_download(repo_id, name, revision=revision, repo_type=repo_type, cache_dir=root.parents[2])
        else:
            hf_hub_download(repo_id, name, revision=revision, repo_type=repo_type, local_dir=root)
    if path.stat().st_size != size:
        raise ValueError(f'{path} has the wrong size. Move it aside and rerun to fetch the pinned file.')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256:
            raise ValueError(f'{path} SHA-256 differs from the original run.')
    print(f'Verified {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('vinci', 'all'), default='vinci')
    parser.add_argument('--data-root', type=Path, help='VinciCoder Parquet directory, HF cache or dataset parent')
    parser.add_argument('--model-dir', type=Path, help='Qwen3-VL-8B-Instruct directory')
    parser.add_argument('--verify-only', action='store_true', help='Only check local files, never download')
    args = parser.parse_args()
    if args.data_root is None and args.model_dir is None:
        parser.error('Supply --data-root, --model-dir, or both.')
    if args.data_root:
        layout = json.loads((METADATA / 'public_sources.json').read_bytes())
        for shard in layout['shards']:
            if args.source != 'all' and shard['pool'] != args.source:
                continue
            repo, revision = layout['sources'][shard['pool']]
            root = dataset_dir(args.data_root.expanduser().resolve(), repo, revision)
            fetch(root, repo, revision, shard['shard_path'], shard['size'], shard['sha256'],
                  'dataset', args.verify_only)
    if args.model_dir:
        for item in json.loads((METADATA / 'base_model_files.json').read_bytes()):
            fetch(args.model_dir.expanduser(), item['repo'], item['rev'], item['path'],
                  item['bytes'], item['sha256'], 'model', args.verify_only)


if __name__ == '__main__':
    main()

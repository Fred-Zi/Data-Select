#!/usr/bin/env python3
"""Export PRISM v5 Top 40% from the same full score tables used for 10–30%."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


SOURCES = ('JanusCode', 'VinciCoder')
HEADER = b'selection_rank\tselected\trecord_key\tsource\tshard\trow_index\n'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export(source, number, reference, frozen, index, inputs, metadata, stage):
    dataset = metadata['datasets'][source]
    score_file = Path(f'scores/fullscale/prism_top10/{source}.npy')
    require(sha(reference / score_file) == dataset['ranking_sha256'], f'{source}: score hash')
    scores = np.load(reference / score_file, mmap_mode='r')
    eligible = index['eligible'] & (index['source'] == number)
    train_indices = np.flatnonzero(eligible & (index['split'] == 0))
    require(np.array_equal(train_indices, scores['index']), f'{source}: score index')
    require(np.array_equal(index['key'][train_indices], scores['key']), f'{source}: score keys')
    pool = np.arange(len(train_indices))
    if source == 'JanusCode':
        pool = pool[index['image_count'][train_indices] > 0]
    n = len(pool)
    require(n == dataset['eligible_training_pool'], f'{source}: eligible pool size')
    require(np.all(scores['score_available'][pool]) and np.isfinite(scores['score'][pool]).all(),
            f'{source}: incomplete scores in the frozen pool')
    # Integer half-up budget and bytewise tie-breaking match cohort20.py and select30.py.
    k = (40 * n + 50) // 100
    order = np.lexsort((scores['key'][pool].view('S32'), scores['score'][pool]))
    chosen = index[train_indices[pool[order[:k]]]]
    require(len(np.unique(chosen['key'])) == k, f'{source}: duplicate selected key')

    dev_keys = {bytes.fromhex(key) for key in json.loads((frozen / f'{source}_dev.json').read_text())['ids']}
    candidates = index[eligible & (index['split'] == 1)]
    dev = candidates[[bytes(key) in dev_keys for key in candidates['key']]]
    require(len(dev) == len(dev_keys) == 512, f'{source}: frozen dev count')
    require(not np.intersect1d(chosen['component'], dev['component']).size, f'{source}: shared dev component')

    prior = {item['count']: item for item in metadata['files']
             if item['source'] == source and item['ratio_percent'] in (10, 20, 30)}
    require({item['ratio_percent'] for item in prior.values()} == {10, 20, 30}, f'{source}: prior releases')
    result = stage / f'{source}-top40.tsv.gz'
    ordered = hashlib.sha256()
    with result.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0,
                                                compresslevel=3) as stream:
        stream.write(HEADER)
        for rank, row in enumerate(chosen, 1):
            shard = inputs[int(row['shard'])]
            row_no = int(row['row'])
            key = bytes(row['key']).hex()
            path = shard['shard']
            require(shard['source'] == source and shard['revision'] == dataset['revision']
                    and 0 <= row_no < shard['N'], f'{source}: invalid shard coordinates at {rank}')
            expected_key = hashlib.sha256(f"{source}@{dataset['revision']}:{path}:{row_no}".encode()).hexdigest()
            require(key == expected_key, f'{source}: key does not match coordinates at {rank}')
            stream.write(f'{rank}\t1\t{key}\t{source}\t{path}\t{row_no}\n'.encode())
            ordered.update((key + '\n').encode())
            if rank in prior:
                require(ordered.hexdigest() == prior[rank]['ordered_keys_sha256'],
                        f'{source}: historical {prior[rank]["ratio_percent"]}% prefix')
    return dict(file=result.name, source=source, ratio_percent=40, count=k, sha256=sha(result),
                ordered_keys_sha256=ordered.hexdigest(), ranking_file=score_file.as_posix(),
                ranking_sha256=dataset['ranking_sha256'], verified_prefix_percent=[10, 20, 30])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True,
                        help='Original PRISM reference directory containing the frozen manifests/ and scores/ trees')
    parser.add_argument('--metadata', type=Path, required=True,
                        help='Published selection-labels/prism/metadata.json containing the 10, 20 and 30 percent entries')
    parser.add_argument('--output-dir', type=Path, required=True, help='New output directory for TSVs and metadata additions')
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    frozen = args.reference / 'manifests/public_seed42_fullscale_v3/freeze_v1'
    require(sha(frozen / 'sample_index.npy') == metadata['frozen_index_sha256'], 'frozen index hash')
    require(sha(frozen / 'input_lock.json') == metadata['input_lock_sha256'], 'shard lock hash')
    index = np.load(frozen / 'sample_index.npy', mmap_mode='r')
    inputs = json.loads((frozen / 'input_lock.json').read_text())['inputs']
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f'Output already exists: {args.output_dir}')
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / 'export'
        stage.mkdir()
        additions = [export(source, number, args.reference, frozen, index, inputs, metadata, stage)
                     for number, source in enumerate(SOURCES)]
        (stage / 'metadata-additions.json').write_text(json.dumps(additions, indent=2) + '\n')
        stage.rename(args.output_dir)
    for entry in additions:
        print(entry['file'], entry['count'], entry['sha256'])


if __name__ == '__main__':
    main()

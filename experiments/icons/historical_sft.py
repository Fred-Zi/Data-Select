"""Replay the ICONS final optimizer and the paired frozen-dev evaluation."""
from contextlib import closing
import json
import math
import os
import sqlite3

import numpy as np

from plan import B, hashfile, save


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def train_order(root):
    manifests = root / 'manifests'
    receipt = read(manifests / 'selection.json')
    plan = read(manifests / 'plan.json')
    order = np.load(manifests / 'final.npy', allow_pickle=False)
    check(len(order) == len(np.unique(order)) == receipt['K'] == plan['K']
          and hashfile(manifests / 'final.npy') == receipt['order_sha256']
          and hashfile(manifests / 'selected_ids.tsv.gz') == receipt['ids_sha256'],
          'Final training order, ranked IDs or budget differ from the completed selection.')
    return order


def report_rows(root, stage, order):
    folder = root / 'results' / stage
    done = read(folder / 'done.json')
    blocks = math.ceil(len(order) / B)
    order_file = root / 'manifests' / ('final.npy' if stage == 'final' else 'dev.npy')
    check((done['stage'], done['n'], done['blocks'], done['order']) ==
          (stage, len(order), blocks, hashfile(order_file)), f'Invalid {stage} completion receipt')
    for block in range(blocks):
        name = f'{block:06d}.json'
        path = folder / name
        expected = order[block * B:(block + 1) * B]
        ack = read(root / 'acks' / stage / name)
        check(ack == dict(order=done['order'], count=len(expected), sha256=hashfile(path)),
              f'{path}: output differs from block receipt')
        yield expected, read(path)


def verify_training(root, order):
    receipt = read(root / 'results/final/done.json')
    path = root / 'adapters/final/adapter_model.safetensors'
    check(hashfile(path) == receipt['adapter'] and (path.parent / 'adapter_config.json').is_file(),
          'Final LoRA differs from its completion receipt')
    processed = 0
    with closing(sqlite3.connect((root / 'manifests/design.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        for expected, event in report_rows(root, 'final', order):
            steps = event['steps']
            ids = [i for step in steps for i in step['ids']]
            keys = [k for step in steps for k in step['keys']]
            check(ids == expected.tolist() and len(keys) == len(ids), 'Final SFT row order differs')
            for idx, key in zip(ids, keys):
                stored = db.execute("SELECT key FROM samples WHERE id=? AND stage='train'", (idx,)).fetchone()
                check(stored is not None and stored[0].hex() == key, f'Final SFT ID/key mismatch at {idx}')
            processed += len(ids)
    return dict(train_count=processed, adapter_sha256=receipt['adapter'])


def bind_dev(root, stage, identity):
    folder = root / 'results' / stage
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / 'model_identity.json'
    if file.is_file():
        check(read(file) == identity, f'{folder}: cached dev outputs belong to different weights or IDs')
    else:
        check(not any(folder.glob('*.json')), f'{folder}: dev outputs have no model identity')
        save(file, identity)


def run_worker(device, blocks, args):
    os.environ['ICONS_RUN_ROOT'] = str(args.state_dir)
    import worker
    from native_rows import NativeRows
    root = args.state_dir
    manifests = root / 'manifests'
    sources = read(manifests / 'pool.json')['sources']
    with closing(sqlite3.connect((manifests / 'design.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True)) as db, \
         NativeRows(args.data_root, sources) as reader:
        def items(ids):
            for item in ids:
                idx = int(item)
                loc = db.execute('SELECT file,pos,key,task FROM samples WHERE id=?', (idx,)).fetchone()
                check(loc is not None, f'Frozen sample {idx} missing')
                yield idx, *reader.read(*loc)
        for stage in (('dev_base', 'dev') if args.stage == 'dev' else ('final',)):
            worker.main(stage, block_reader=items, model_dir=args.model_dir)


def evaluate_dev(root, dev, training):
    def load(stage):
        rows = []
        for ids, block in report_rows(root, stage, dev):
            check([r['id'] for r in block] == ids.tolist(), f'{stage}: dev IDs differ from the frozen order')
            rows.extend(block)
        return rows

    base, final = load('dev_base'), load('dev')
    tokens = sum(r['tokens'] for r in final)
    with closing(sqlite3.connect((root / 'manifests/design.sqlite').as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        for b, f in zip(base, final, strict=True):
            stored = db.execute("SELECT key FROM samples WHERE id=? AND stage='eval'", (f['id'],)).fetchone()
            check(stored is not None and stored[0].hex() == b['key'] == f['key']
                  and b['tokens'] == f['tokens'] > 0 and math.isfinite(f['loss_sum']) and math.isfinite(b['loss_sum']),
                  f"Invalid paired dev record at {f['id']}")
    generated = final[0].get('reload_generation', [])
    check(0 < len(generated) <= 12, 'Missing greedy generation probe from the reloaded final adapter')
    metrics = dict(**training, rows=len(final), tokens=tokens, base_dev_token_nll=sum(r['loss_sum'] for r in base)/tokens,
                   dev_token_nll=sum(r['loss_sum'] for r in final)/tokens, reload_generation=generated)
    save(root / 'results/dev/metrics.json', metrics)
    return metrics

import io
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from transformers import Qwen3VLForConditionalGeneration

import extractor
from catalog import P, atomic, compact, dbopen, digest, local_shard, plan, pq, release, stream, unpack
from devset import family
from inputs import prepare
from prefetch import ordered_map, processor


def volume(s):
    extra = P('/root/scalselect-full-features')
    extra.mkdir(exist_ok=True)
    directory = max([P.cwd() / 'features', extra], key=lambda p: shutil.disk_usage(p).free)
    return str(directory / f"{s['id']}.f32")


def inspect_row(item, s, dev, held_templates, task, held):
    i, raw = item
    key = digest(compact([s['repo'], s['rev'], s['path'], i]))
    code, images, length, a, b = '', [], 0, 0, 0
    check_seen = False
    ready = record = None
    if s['pool'] == 'janus' and not raw['images']:
        tag = 'excluded:janus_no_image'
    elif held:
        tag = 'excluded:held_dev_family'
    else:
        try:
            record = unpack(s, i, raw)
            images = record['images']
            code = digest(record['messages'][-1]['content'])
            if s['pool'] == 'janus' and family(task, record['messages']) in held_templates:
                tag = 'excluded:visual_dev_template'
            elif any(h in dev for h in [code, *images]):
                tag = 'excluded:dev_duplicate'
            else:
                check_seen = True
                proc = processor()
                tok = proc.tokenizer
                x, q, vis, a, b, _ = prepare(record, processor=proc)
                length = x['input_ids'].shape[1]
                if length <= 32768:
                    if x['input_ids'][0, a:b].tolist() != tok(record['messages'][-1]['content'], add_special_tokens=False).input_ids:
                        raise ValueError('incomplete_GT_span')
                    for raw_image in record['_image_bytes']:
                        try:
                            with Image.open(io.BytesIO(raw_image)) as im:
                                im.load()
                        except OSError as exc:
                            raise ValueError('corrupt_image') from exc
                if length > 32768:
                    tag = 'excluded:over32k'
                elif not vis:
                    tag = 'no_image'
                elif not any(pos > vis[-1] and tok.decode(x['input_ids'][0, pos:pos+1]).strip() for pos in q):
                    tag = 'no_visible_query'
                else:
                    tag = 'supported'
        except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, IndexError, TypeError) as err:
            tag = 'excluded:invalid_input:' + type(err).__name__ + ':' + str(err)[:70]
    if tag == 'supported':
        # Delay propagation until the ordered writer has applied the duplicate policy.
        try:
            ready = prepare(record, True, processor=processor())
        except Exception as exc:
            ready = exc
    return i, key, tag, code, images, length, a, b, check_seen, record, ready


def scan():
    torch.set_num_threads(1)
    c = dbopen()
    dev = set()
    for path in ['configs/janus_visual_dev.jsonl', '../manifests/vinci_dev.jsonl']:
        for line in P(path).read_text().splitlines():
            d = json.loads(line)
            dev.update([d['code_hash'], *d['images']])
    templates = set(json.loads(P('configs/janus_dev_templates.json').read_text()))
    complete = {si for si, in c.execute('select si from shards where done=1')}
    pending = [s for s in plan() if s['id'] not in complete]
    workers = int(os.environ.get('SCAL_CPU_WORKERS', '4'))
    with ThreadPoolExecutor(max_workers=1) as fetcher:
        next_file = None
        for pos, s in enumerate(pending):
            p = next_file.result() if next_file else local_shard(s)
            next_file = None
            if pos + 1 < len(pending):
                ahead = pending[pos+1]
                if shutil.disk_usage('/dev/shm').free > ahead['size']:
                    next_file = fetcher.submit(local_shard, ahead)
            si = s['id']
            num = pq.ParquetFile(p, memory_map=True).metadata.num_rows
            state = c.execute('select feature_path from shards where si=?', (si,)).fetchone()
            fpath = state[0] if state else volume(s)
            c.execute('insert or ignore into shards(si,pool,expected,feature_path) values(?,?,?,?)',(si,s['pool'],num,fpath))
            c.commit()
            start, fn = c.execute('select coalesce(max(i)+1,0),coalesce(max(fi)+1,0) from records where si=?',(si,)).fetchone()
            print('ordered scan', s['path'], 'resume', start, 'workers', workers, flush=True)
            audit = P('logs') / f"reference_{s['pool']}.json"
            inspect = partial(inspect_row, s=s, dev=dev, held_templates=templates, task=P(s['path']).stem.split('-000')[0], held=s['pool']=='vinci' and s['path']=='plot2code_circuit.parquet')
            with open(fpath, 'a+b') as ff:
                if ff.seek(0,2) < fn*16384:
                    raise IOError('feature store shorter than committed index')
                ff.truncate(fn*16384)
                ff.seek(0,2)
                for i,key,tag,code,images,length,a,b,check_seen,record,ready in ordered_map(inspect, stream(p,start), workers):
                    idx = None
                    if check_seen and any(c.execute('select 1 from seen where h=?',(h,)).fetchone() for h in [code,*images]):
                        tag, length, a, b = 'excluded:duplicate', 0, 0, 0
                    if not tag.startswith('excluded:'):
                        if tag == 'supported':
                            cached = P('../cache/features-v1') / (key+'.npy')
                            ref = not audit.exists() and length <= 1800
                            if cached.exists() and not ref:
                                v = np.load(cached)
                            else:
                                if isinstance(ready, Exception):
                                    raise ready
                                if extractor.model is None:
                                    extractor.model = Qwen3VLForConditionalGeneration.from_pretrained('models', dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'':'cuda'}).eval()
                                v, details = extractor.extract(record, ref, ready)
                                if ref:
                                    atomic(audit, dict(key=key, **details))
                            assert v.shape == (4096,) and np.isfinite(v).all()
                            idx = fn
                            ff.write(v.astype('<f4',copy=False).tobytes())
                            fn += 1
                        c.executemany('insert or ignore into seen values(?)',[(h,) for h in [code,*images]])
                    c.execute('insert into records(si,i,k,tag,code,images,seq,a,b,fi) values(?,?,?,?,?,?,?,?,?,?)',(si,i,key,tag,code,compact(images),length,a,b,idx))
                    if (i+1)%64 == 0 or i+1 == num:
                        ff.flush()
                        os.fsync(ff.fileno())
                        c.commit()
                        atomic('progress/scan.json',dict(pool=s['pool'],shard=s['path'],shard_id=si,shard_rows=num,committed_rows=i+1,native_features=fn,time=time.time()))
            assert c.execute('select count(*) from records where si=?',(si,)).fetchone()[0] == num
            c.execute('update shards set done=1 where si=?',(si,))
            c.commit()
            release(p)
            print('complete',s['path'],num,fn,flush=True)


if __name__ == '__main__':
    scan()

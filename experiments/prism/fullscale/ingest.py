"""Public full-source native records + CPU 32K eligibility, sample-level resume.

Images are hashed, validated, then evicted from a per-record temporary directory.
Stored records require source-row image rehydration before GPU use. No rankings
or trained weights are produced by this CPU-only stage.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import concurrent.futures
import fcntl
import hashlib
import io
import json
import pathlib
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from common import encode, processor
CFG = json.loads((ROOT/'configs/fullscale/run.json').read_text())
LOCK = json.loads((ROOT/'source_lock.json').read_text())
OUT = ROOT/CFG['persistent_data_root']
LOG = ROOT/'logs/fullscale/ingestion'
STAGING = pathlib.Path('/dev/shm') / (ROOT.name+'-fullscale-ingestion')
RESERVE = CFG['persistent_reserve_bytes']
PROC = None


def sha(value):
    return hashlib.sha256(value).hexdigest()


def guard(extra=0):
    # Additional headroom covers SQLite journals and concurrent task writes.
    if shutil.disk_usage(ROOT).free < RESERVE + 64*2**20 + extra:
        raise RuntimeError('BLOCKED_DISK: configured 5 GiB reserve plus atomic-write headroom')


def dump(path, obj):
    guard()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(path)


def tasks():
    return [(s, o) for s in ['JanusCode', 'VinciCoder']
            for o in LOCK[s]['parquet_object_lock']['parquet_objects']]


def basename(source, obj):
    return sha((source+'@'+LOCK[source]['revision']+':'+obj['path']).encode())[:24]


def parse(source, obj, rowno, group, row, workdir):
    global PROC
    from PIL import Image
    if PROC is None:
        import torch
        torch.set_num_threads(1)
        PROC = processor()
    spec = LOCK[source]
    key = sha(f"{source}@{spec['revision']}:{obj['path']}:{rowno}".encode())
    msgs = row.get('messages')
    if msgs is None:
        msgs = [{'role':'user','content':row['user_content']},
                {'role':'assistant','content':row['assistant_content']}]
    raw = {k:v for k,v in row.items() if k not in ['images','image']}
    images = (row.get('images') or []) if 'images' in row else [{'bytes':row.get('image')}]
    hashes, dimensions, paths, issues, public_paths = [], [], [], [], []
    for i, im in enumerate(images):
        b = im.get('bytes') if isinstance(im, dict) else None
        public_paths.append(im.get('path') if isinstance(im, dict) else None)
        if not b:
            hashes.append(None); dimensions.append(None); paths.append(None)
            issues.append('missing_public_image_bytes')
            continue
        hashes.append(sha(b))
        try:
            with Image.open(io.BytesIO(b)) as pil:
                dimensions.append(list(pil.size))
        except Exception as e:
            dimensions.append(None); issues.append('invalid_image:'+str(e))
        if shutil.disk_usage(STAGING).free < len(b)+2*2**30:
            raise RuntimeError('BLOCKED_IMAGE_STAGING_SPACE')
        path = pathlib.Path(workdir)/str(i)
        path.write_bytes(b); paths.append(str(path))
    code = sha('\n'.join(m['content'] for m in msgs if m['role']=='assistant').encode())
    template = sha(re.sub(r'\d+', '<n>', next((m['content'] for m in msgs if m['role']=='user'),'')).encode())
    record = dict(record_key=key, source=source, repo=spec['repo'], revision=spec['revision'],
                  source_shard=obj['path'], source_row=rowno, row_group=group,
                  task=str(row.get('category') or obj['path'].split('/')[-1].split('-000')[0].replace('.parquet','')),
                  messages=msgs, images=paths, image_count=len(images), image_hashes=hashes,
                  image_dimensions=dimensions, public_image_paths=public_paths,
                  code_hash=code, template_group=template,
                  duplicate_group=sha((code+str(hashes)).encode()),
                  record_hash=sha(json.dumps(raw,sort_keys=True,ensure_ascii=False).encode()),
                  native_schema=list(row), issues=issues)
    try:
        if issues:
            raise ValueError(';'.join(issues))
        batch, meta = encode(PROC, record, CFG['training']['max_length'])
        del batch
        eligibility = dict(eligible=True, meta=meta)
    except Exception as e:
        eligibility = dict(eligible=False, reason=repr(e))
    record['images'] = [None]*len(images)
    record['image_storage'] = 'source_row_rehydration_required; image bytes not persisted'
    record['eligibility'] = eligibility
    return record


def worker(item, limit=0):
    import fsspec
    import pyarrow.parquet as pq
    source, obj = item
    stem = basename(source, obj)
    database = OUT/(stem+'.sqlite')
    statefile = LOG/(stem+'.json')
    if statefile.exists():
        old = json.loads(statefile.read_text())
        if old.get('complete'):
            return old
    start = time.monotonic()
    state = dict(source=source, shard=obj['path'], revision=LOCK[source]['revision'],
                 complete=False, CUDA_VISIBLE_DEVICES='', pid=os.getpid(),
                 database=str(database.relative_to(ROOT)))
    db = None
    try:
        guard()
        db = sqlite3.connect(database)
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS records (source_row INTEGER PRIMARY KEY, record_key BLOB UNIQUE NOT NULL, payload BLOB NOT NULL, eligible INTEGER NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        identity = json.dumps({'source':source,'revision':LOCK[source]['revision'],'shard':obj['path'],
                               'config_sha256':sha((ROOT/'configs/fullscale/run.json').read_bytes())},sort_keys=True)
        prev = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if prev:
            assert prev[0]==identity, 'configuration changed; do not mix partial runs'
        else:
            db.execute("INSERT INTO metadata VALUES ('identity',?)",(identity,));db.commit()
        n, last = db.execute('SELECT count(*),max(source_row) FROM records').fetchone()
        assert not n or last+1==n, 'non-contiguous partial source; repair required'
        state['records'] = n
        state['state'] = 'OPENING_PUBLIC_SHARD'
        dump(statefile,state)
        url=f"https://hf-mirror.com/datasets/{LOCK[source]['repo']}/resolve/{LOCK[source]['revision']}/{obj['path']}"
        with fsspec.open(url,block_size=8*2**20,client_kwargs={'trust_env':True},timeout=180) as stream:
            assert stream.size==obj['size'], 'locked file size mismatch'
            pf=pq.ParquetFile(stream);state['source_rows']=pf.metadata.num_rows
            offsets=[];offset=0
            for group in range(pf.num_row_groups):
                offsets.append(offset);offset+=pf.metadata.row_group(group).num_rows
            processed=0
            for group,offset in enumerate(offsets):
                if offset+pf.metadata.row_group(group).num_rows<=n:
                    continue
                state.update(records=n,state='READING_PUBLIC_ROW_GROUP',row_group=group,
                             row_group_rows=pf.metadata.row_group(group).num_rows,
                             seconds=time.monotonic()-start)
                dump(statefile,state)
                table=pf.read_row_group(group)
                for i in range(max(0,n-offset),table.num_rows):
                    rowno=offset+i
                    row=table.slice(i,1).to_pylist()[0]
                    with tempfile.TemporaryDirectory(prefix=stem+'-',dir=STAGING) as tmp:
                        record=parse(source,obj,rowno,group,row,tmp)
                    payload=zlib.compress(json.dumps(record,ensure_ascii=False,separators=(',',':')).encode(),6)
                    with (OUT/'write.lock').open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX);guard(len(payload)+2**20)
                        db.execute('INSERT INTO records VALUES (?,?,?,?)',
                                   (rowno,bytes.fromhex(record['record_key']),payload,int(record['eligibility']['eligible'])))
                        db.commit()
                    n+=1;processed+=1
                    if processed%32==0 or n==1:
                        state.update(records=n,last_source_row=rowno,seconds=time.monotonic()-start,
                                     state='RUNNING_CPU_NATIVE_INGESTION_AND_32K_ELIGIBILITY')
                        dump(statefile,state)
                        print(json.dumps(state,ensure_ascii=False),flush=True)
                    if limit and processed>=limit:
                        state.update(records=n,last_source_row=rowno,state='PILOT_LIMIT_REACHED',seconds=time.monotonic()-start)
                        dump(statefile,state);return state
                del table
            state.update(complete=True,records=n,eligible=db.execute('SELECT sum(eligible) FROM records').fetchone()[0],
                         state='SHARD_COMPLETE',seconds=time.monotonic()-start)
            assert n==pf.metadata.num_rows
    except Exception:
        state.update(state='FAILED_OR_BLOCKED_RESUMABLE',error=traceback.format_exc(),seconds=time.monotonic()-start)
    finally:
        if db is not None:
            db.close()
    try:
        dump(statefile,state)
    except RuntimeError:
        pass  # SQLite sample commits remain the source of truth at reserve exhaustion.
    print(json.dumps(state,ensure_ascii=False),flush=True)
    return state


def retry_worker(item,limit):
    for attempt in range(3):
        state=worker(item,limit)
        if state.get('complete') or state.get('state')=='PILOT_LIMIT_REACHED':
            return state
        if 'BLOCKED_' in state.get('error',''):
            return state
        if attempt<2:
            time.sleep(5*(attempt+1))
    return state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',choices=['JanusCode','VinciCoder'])
    parser.add_argument('--shard')
    parser.add_argument('--limit-per-shard',type=int,default=0)
    parser.add_argument('--first-shard-per-source',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);LOG.mkdir(parents=True,exist_ok=True);STAGING.mkdir(parents=True,exist_ok=True)
    # Singleton avoids concurrent duplicate schedulers inserting the same samples.
    lease=(OUT/'ingestion.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    execution={p:sha((ROOT/p).read_bytes()) for p in
               ['fullscale/ingest.py','scripts/common.py','configs/run.json',
                'configs/fullscale/run.json','source_lock.json','environment.lock']}
    execution_path=OUT/'execution_lock.json'
    if execution_path.exists():
        assert json.loads(execution_path.read_text())==execution, 'implementation or configuration changed; isolate a new run'
    else:
        dump(execution_path,execution)
    todo=[t for t in tasks() if (not args.source or t[0]==args.source) and (not args.shard or t[1]['path']==args.shard)]
    if args.first_shard_per_source:
        first={}
        for t in todo:
            first.setdefault(t[0],t)
        todo=list(first.values())
    else:
        # Interleave sources and finish small shards first to expose schemas early.
        buckets={s:sorted([t for t in todo if t[0]==s],key=lambda t:(t[1]['size'],t[1]['path']))
                 for s in ['JanusCode','VinciCoder']}
        todo=[]
        while any(buckets.values()):
            for s in buckets:
                if buckets[s]:todo.append(buckets[s].pop(0))
    assert todo, 'no matching public shards'
    # Workers inherit no held SQLite connection; task sequence is source/shard stable.
    with concurrent.futures.ProcessPoolExecutor(CFG['ingestion_workers']) as pool:
        futures=[pool.submit(retry_worker,t,args.limit_per_shard) for t in todo]
        states=[f.result() for f in futures]
    complete=all(x.get('complete') for x in states)
    dump(LOG/'summary.json',dict(complete=complete,source_records=sum(x.get('records',0) for x in states),
                                shards=states,rankings_complete=False,training_started=False))
    sys.exit(0 if complete or args.limit_per_shard else 2)


if __name__=='__main__':
    main()

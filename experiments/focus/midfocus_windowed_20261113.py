"""Bounded concurrent chunk publication; unchanged frozen per-row Focus pipeline."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import io
import json
import multiprocessing
from pathlib import Path
import sqlite3
import time
import numpy as np
import vinci_midfocus_20261113 as run
from runtime import atomic_json

WINDOW=8
WORKERS=8


def render(producer,executor_factory=None):
    run.guard()
    scheduling=run.read(run.ROOT/'scheduling_protocol.json')
    assert scheduling['script_sha256']==run.sha(__file__)
    chunks=[c for c in run.read(run.ROOT/'chunks.json') if c['producer']==producer]
    journal=sqlite3.connect(run.ROOT/'journal'/f'producer{producer}.sqlite')
    journal.execute('PRAGMA journal_mode=WAL')
    journal.execute('CREATE TABLE IF NOT EXISTS completed(id INTEGER PRIMARY KEY,report TEXT NOT NULL,target BLOB)')
    journal.commit()
    seen=Counter();gpu_jobs=[];active={};pending={};cursor=0;completed_chunks=0
    factory=executor_factory or (lambda:ProcessPoolExecutor(max_workers=WORKERS,mp_context=multiprocessing.get_context('spawn')))
    pool=factory()

    def publish(chunk,outputs=None):
        nonlocal completed_chunks
        meta_path,masks_path,score_path=run.chunk_paths(chunk['name'])
        if outputs is not None:
            rows=[outputs[sid][0] for sid in chunk['ids']]
            masks={str(sid):outputs[sid][1] for sid in chunk['ids'] if outputs[sid][1] is not None}
            tmp=masks_path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:np.savez_compressed(stream,**masks)
            tmp.replace(masks_path)
            metadata=dict(name=chunk['name'],ids=chunk['ids'],rows=rows,
                masks_sha256=run.sha(masks_path),protocol_sha256=run.sha(run.ROOT/'protocol.json'),
                render_scheduler_sha256=scheduling['script_sha256'])
            atomic_json(meta_path,metadata)
            journal.executemany('DELETE FROM completed WHERE id=?',((sid,) for sid in chunk['ids']))
            journal.commit()
            print('rendered_chunk',chunk['name'],len(rows),dict(Counter(r['state'] for r in rows)),flush=True)
        else:
            metadata=run.read(meta_path)
            assert metadata['ids']==chunk['ids'] and metadata['protocol_sha256']==run.sha(run.ROOT/'protocol.json')
            assert metadata['masks_sha256']==run.sha(masks_path)
        seen.update(row['state'] for row in metadata['rows']);completed_chunks+=1
        if any(row['state']=='supported' for row in metadata['rows']):
            gpu_jobs.append(run.score_job(chunk['name']))
        else:
            atomic_json(score_path,dict(state='completed',name=chunk['name'],rows=[],
                metadata_sha256=run.sha(meta_path),protocol_sha256=run.sha(run.ROOT/'protocol.json')))
        atomic_json(run.ROOT/'progress'/f'render{producer}.json',dict(state='running',rows=sum(seen.values()),
            counts=dict(seen),last_chunk=chunk['name'],completed_chunks=completed_chunks,
            gpu_jobs=len(gpu_jobs),window_chunks=WINDOW,timestamp=time.time()))

    try:
        while cursor<len(chunks) or active:
            run.reserve(2)
            while cursor<len(chunks) and len(active)<WINDOW:
                chunk=chunks[cursor];cursor+=1
                if run.chunk_paths(chunk['name'])[0].exists():publish(chunk);continue
                saved={}
                for sid in chunk['ids']:
                    row=journal.execute('SELECT report,target FROM completed WHERE id=?',(sid,)).fetchone()
                    if row:saved[sid]=(json.loads(row[0]),None if row[1] is None else np.load(io.BytesIO(row[1]),allow_pickle=False))
                if len(saved)==len(chunk['ids']):publish(chunk,saved);continue
                active[chunk['name']]=dict(chunk=chunk,rows=saved)
                for sid in chunk['ids']:
                    if sid not in saved:pending[pool.submit(run.render_one,sid)]=(chunk['name'],sid)
            if not pending:continue
            done,_=wait(pending,return_when=FIRST_COMPLETED,timeout=30)
            for future in done:
                name,sid=pending.pop(future)
                try:report,target=future.result()
                except BaseException as exc:
                    atomic_json(run.ROOT/'progress'/f'failure{producer}.json',dict(state='failed',sample_id=sid,
                        chunk=name,error=type(exc).__name__+':'+str(exc),timestamp=time.time(),scheduler='windowed'))
                    raise
                assert report['id']==sid
                active[name]['rows'][sid]=(report,target)
                data=None
                if target is not None:
                    buf=io.BytesIO();np.save(buf,target,allow_pickle=False);data=buf.getvalue()
                journal.execute('INSERT OR REPLACE INTO completed VALUES(?,?,?)',(sid,json.dumps(report,ensure_ascii=False),data))
                journal.commit()
                if len(active[name]['rows'])==len(active[name]['chunk']['ids']):
                    item=active.pop(name);publish(item['chunk'],item['rows'])
            atomic_json(run.ROOT/'progress'/f'current{producer}.json',dict(state='running',
                completed_chunks_rows=sum(seen.values()),inflight_chunks={n:len(s['rows']) for n,s in active.items()},
                partial_journal_rows=journal.execute('SELECT COUNT(*) FROM completed').fetchone()[0],
                pending_samples=len(pending),window_chunks=WINDOW,workers=WORKERS,timestamp=time.time()))
        pool.shutdown(wait=True)
    except BaseException:
        journal.commit()
        for future in pending:future.cancel()
        processes=list(getattr(pool,'_processes',{}).values())
        for process in processes:
            if process.is_alive():process.terminate()
        pool.shutdown(wait=True,cancel_futures=True)
        raise
    finally:journal.close()
    atomic_json(run.ROOT/'progress'/f'render{producer}.json',dict(state='completed',rows=sum(seen.values()),
        counts=dict(seen),gpu_jobs=gpu_jobs,timestamp=time.time(),scheduler='windowed'))
    run.job(f'820_midfocus_r3_verify_producer{producer}','cpu',['verify','--producer',str(producer)],
        deps=[f'800_midfocus_r3_window{producer}']+gpu_jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--producer',type=int,choices=[0,1],required=True)
    args=parser.parse_args();render(args.producer)

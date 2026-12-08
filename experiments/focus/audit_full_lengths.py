"""Resumable CPU-only full-pool exact token lengths, without image payloads."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sqlite3
import time
from adapter import PLACEHOLDER_CONTRACT
from audit_training_contracts import text_batches
from image_budget import TRAINING_CONTRACT
from native_lengths import lengths_text,token_lengths,LENGTH_CONTRACT
from runtime import atomic_json

ROOT=Path('/storage/zjs')
OUT=ROOT/'data/manifests/lengths_v2'
REPORT=ROOT/'res/selection_v2/reports/full_pool_lengths.json'
_processor=None


def get_processor():
    global _processor
    if _processor is None:
        from transformers import AutoProcessor
        _processor=AutoProcessor.from_pretrained(str(ROOT/'modelhub/Qwen3-VL-8B-Instruct'),local_files_only=True)
    return _processor


def source_audit(marker_path):
    started=time.time();info=json.loads(Path(marker_path).read_text());dataset=Path(marker_path).parent.parent.name
    source=Path(info['source']);out=OUT/dataset/(source.stem+'.sqlite');out.parent.mkdir(parents=True,exist_ok=True)
    marker=out.with_suffix('.complete.json')
    if marker.exists():
        saved=json.loads(marker.read_text());assert saved['length_contract']==LENGTH_CONTRACT
        return saved
    processor=get_processor();db=sqlite3.connect(out,timeout=60)
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT)')
    saved=db.execute("SELECT value FROM metadata WHERE key='length_contract'").fetchone()
    if saved:assert saved[0]==LENGTH_CONTRACT
    else:db.execute('INSERT INTO metadata VALUES (?,?)',('length_contract',LENGTH_CONTRACT))
    db.execute('CREATE TABLE IF NOT EXISTS lengths (row_index INTEGER PRIMARY KEY,record_key TEXT,task TEXT,prefill_tokens INTEGER,full_tokens INTEGER,image_grid_json TEXT,scal_causal_order_possible INTEGER,status TEXT,reason TEXT)')
    last=db.execute('SELECT MAX(row_index) FROM lengths').fetchone()[0];skip=0 if last is None else last+1
    original=sqlite3.connect('file:'+info['index']+'?mode=ro',uri=True)
    metadata=iter(original.execute('SELECT row_index,task,image_count,images_json FROM records WHERE row_index>=? ORDER BY row_index',(skip,)))
    seen=0;processed=skip
    for batch in text_batches(source,dataset):
        prepared=[];pending=[];errors=[]
        for record in batch:
            i=seen;seen+=1
            if i<skip:continue
            row_index,task,n,images_raw=next(metadata);assert row_index==i
            key=f'{dataset}:{source.stem}:{i}'
            try:
                images=json.loads(images_raw);assert len(images)==n
                if any(im['status']!='decoded' for im in images):raise ValueError('Unresolved image dimensions')
                sizes=[(im['width'],im['height']) for im in images]
                messages=([dict(role='user',content=record['user_content']),dict(role='assistant',content=record['assistant_content'])]
                          if dataset=='vinci' else record['messages'])
                prepared.append(lengths_text(processor,messages,sizes));pending.append((i,key,task))
            except Exception as exc:
                errors.append((i,key,task,None,None,None,None,'unsupported',type(exc).__name__+':'+str(exc)[:500]))
        rows=token_lengths(processor,prepared) if prepared else []
        records=[(i,key,task,row['prefill_tokens'],row['full_tokens'],json.dumps(row['image_grid_thw']),
                  int(row['scal_causal_order_possible']),'counted',None) for (i,key,task),row in zip(pending,rows)]+errors
        if records:
            db.executemany('INSERT INTO lengths VALUES (?,?,?,?,?,?,?,?,?)',records);db.commit();processed+=len(records)
        if records and (seen//4096!=(seen-len(records))//4096):
            atomic_json(out.with_suffix('.progress.json'),dict(dataset=dataset,source=str(source),rows=processed,
                source_rows=info['rows'],elapsed_seconds=time.time()-started,length_contract=LENGTH_CONTRACT))
    assert seen==info['rows'] and processed==info['rows'],(source,seen,processed,info['rows'])
    assert next(metadata,None) is None
    total,counted,full16,full32,pref8,max_full=db.execute('SELECT COUNT(*),SUM(status="counted"),SUM(full_tokens<=16384),SUM(full_tokens<=32768),SUM(prefill_tokens<=8192),MAX(full_tokens) FROM lengths').fetchone()
    reasons=dict(db.execute('SELECT reason,COUNT(*) FROM lengths WHERE status!="counted" GROUP BY reason'))
    summary=dict(dataset=dataset,source=str(source),index=str(out),rows=total,counted=counted,
        unsupported=total-counted,reasons=reasons,full_16384=full16 or 0,full_32768=full32 or 0,
        focus_prefill_8192=pref8 or 0,max_full_tokens=max_full,elapsed_seconds=time.time()-started,
        length_contract=LENGTH_CONTRACT,placeholder_contract=PLACEHOLDER_CONTRACT,training_image_contract=TRAINING_CONTRACT)
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close();original.close();atomic_json(marker,summary)
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    validation=json.loads((ROOT/'res/selection_v2/reports/native_lengths_validation.json').read_text())
    assert validation['state']=='passed' and validation['length_contract']==LENGTH_CONTRACT
    started=time.time();markers=[p for dataset in ['janus','vinci'] for p in sorted((ROOT/'data/manifests'/dataset/'files').glob('*.complete.json'))]
    assert len(markers)==182
    OUT.mkdir(parents=True,exist_ok=True);completed=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(source_audit,str(p)):p for p in markers}
        for future in as_completed(futures):
            info=future.result();completed.append(info)
            snapshot=dict(state='running',completed_sources=len(completed),total_sources=len(markers),
                completed_rows=sum(r['rows'] for r in completed),expected_rows=2311082,
                counted=sum(r['counted'] for r in completed),unsupported=sum(r['unsupported'] for r in completed),
                full_16384=sum(r['full_16384'] for r in completed),full_32768=sum(r['full_32768'] for r in completed),
                elapsed_seconds=time.time()-started,workers=args.workers,source=str(futures[future]),
                length_contract=LENGTH_CONTRACT,training_eligibility_frozen=False,image_payloads_read=False)
            atomic_json(REPORT,snapshot);print(json.dumps(snapshot),flush=True)
    assert sum(r['rows'] for r in completed)==2311082
    reasons=Counter()
    for source in completed:reasons.update(source['reasons'])
    snapshot.update(state='completed',reasons=dict(reasons),source_summaries=sorted(completed,key=lambda x:(x['dataset'],x['source'])),
        max_full_tokens=max(r['max_full_tokens'] or 0 for r in completed),
        input_answer_truncation_applied=False,source_records_removed=False,formal_selection_started=False)
    atomic_json(REPORT,snapshot)


if __name__=='__main__':main()

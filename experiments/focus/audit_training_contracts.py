"""Full-pool native-message contracts without decoding or copying image bytes.

This independent CPU preparation never freezes splits, rejects long samples,
or changes the original training answers. Exact token limits are a later audit.
"""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import time
import pyarrow as pa
import pyarrow.parquet as pq
from runtime import atomic_json
from adapter import image_placeholder_spans,PLACEHOLDER_CONTRACT

ROOT=Path('/storage/zjs')
OUT=ROOT/'data/manifests/global_v2/training_contracts.sqlite'
REPORT=ROOT/'res/selection_v2/reports/training_contract_audit.json'


def text_batches(path,dataset):
    if dataset=='vinci':
        with pa.memory_map(str(path),'r') as f:
            for batch in pa.ipc.open_stream(f):
                text=batch.select(['user_content','assistant_content'])
                for start in range(0,len(text),256):yield text.slice(start,256).to_pylist()
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=['messages']):yield batch.to_pylist()


def main():
    started=time.time();temp=OUT.with_suffix('.'+PLACEHOLDER_CONTRACT+'.sqlite.partial')
    db=sqlite3.connect(temp,timeout=60)
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS contracts (record_key TEXT PRIMARY KEY,dataset TEXT,task TEXT,row_index INTEGER,sample_id TEXT,image_count INTEGER,placeholders INTEGER,assistant_turns INTEGER,valid INTEGER,reason TEXT,prompt_chars INTEGER,answer_chars INTEGER,bound_images INTEGER,literal_image_tags INTEGER)')
    db.execute('CREATE TABLE IF NOT EXISTS completed_sources (source TEXT PRIMARY KEY,rows INTEGER)')
    for dataset in ['janus','vinci']:
        for marker in sorted((ROOT/'data/manifests'/dataset/'files').glob('*.complete.json')):
            info=json.loads(marker.read_text());source=info['source']
            if db.execute('SELECT 1 FROM completed_sources WHERE source=?',(source,)).fetchone():continue
            metadata=sqlite3.connect('file:'+info['index']+'?mode=ro',uri=True)
            meta=iter(metadata.execute('SELECT row_index,sample_id,task,image_count,images_json,status FROM records ORDER BY row_index'))
            batch_rows=[];count=0
            for records in text_batches(Path(source),dataset):
                for row in records:
                    i,sid,task,n,images_raw,ingest_status=next(meta)
                    assert i==count,(source,i,count)
                    messages=([dict(role='user',content=row['user_content']),dict(role='assistant',content=row['assistant_content'])]
                              if dataset=='vinci' else (row.get('messages') or []))
                    reason=None
                    if not messages or messages[-1].get('role')!='assistant':reason='missing_final_assistant'
                    elif any(m.get('role') not in ['system','user','assistant'] or not isinstance(m.get('content'),str) for m in messages):reason='unsupported_native_message_schema'
                    prompt='\n'.join(m.get('content','') for m in messages[:-1] if isinstance(m.get('content'),str))
                    answer=messages[-1].get('content','') if messages and isinstance(messages[-1].get('content'),str) else ''
                    placeholders=prompt.count('<image>')
                    bound_images=0;literal_tags=0
                    if reason is None:
                        if not prompt.strip() or not answer.strip():reason='empty_native_prompt_or_answer'
                        else:
                            try:
                                bound_images=sum(map(len,image_placeholder_spans(messages[:-1],n)))
                                literal_tags=placeholders-bound_images
                            except ValueError:reason='ambiguous_image_placeholder_binding'
                        if reason is None and any(im.get('status')!='decoded' for im in json.loads(images_raw)):
                            reason='unresolved_input_image'
                    key=f'{dataset}:{Path(source).stem}:{i}'
                    batch_rows.append((key,dataset,task,i,sid,n,placeholders,sum(m.get('role')=='assistant' for m in messages),
                                       int(reason is None),reason,len(prompt),len(answer),bound_images,literal_tags))
                    count+=1
                if len(batch_rows)>=4096:
                    db.executemany('INSERT OR REPLACE INTO contracts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',batch_rows);batch_rows.clear();db.commit()
            assert count==info['rows'],(source,count,info['rows'])
            assert next(meta,None) is None
            if batch_rows:db.executemany('INSERT OR REPLACE INTO contracts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',batch_rows)
            db.execute('INSERT OR REPLACE INTO completed_sources VALUES (?,?)',(source,count));db.commit();metadata.close()
            done=db.execute('SELECT COUNT(*),SUM(rows) FROM completed_sources').fetchone()
            atomic_json(REPORT,dict(state='running',completed_sources=done[0],completed_rows=done[1],total_sources=182,expected_rows=2311082,
                current_source=source,elapsed_seconds=time.time()-started,final_eligibility_frozen=False,
                placeholder_contract=PLACEHOLDER_CONTRACT))
            print(dataset,Path(source).name,count,'sources_done',done[0],flush=True)
    total=db.execute('SELECT COUNT(*) FROM contracts').fetchone()[0]
    assert total==2311082,total
    totals={d:c for d,c in db.execute('SELECT dataset,COUNT(*) FROM contracts GROUP BY dataset')}
    assert totals==dict(janus=803101,vinci=1507981),totals
    valid=db.execute('SELECT COUNT(*) FROM contracts WHERE valid=1').fetchone()[0]
    reasons=dict(db.execute('SELECT reason,COUNT(*) FROM contracts WHERE valid=0 GROUP BY reason'))
    task_counts=[dict(dataset=d,task=t,image_count=n,valid=v,rows=c) for d,t,n,v,c in db.execute(
        'SELECT dataset,task,image_count,valid,COUNT(*) FROM contracts GROUP BY dataset,task,image_count,valid')]
    assistant_counts=[dict(dataset=d,assistant_turns=a,rows=c) for d,a,c in db.execute(
        'SELECT dataset,assistant_turns,COUNT(*) FROM contracts GROUP BY dataset,assistant_turns')]
    literal_summary=db.execute('SELECT COUNT(*),SUM(literal_image_tags) FROM contracts WHERE literal_image_tags>0').fetchone()
    db.execute('CREATE INDEX IF NOT EXISTS contracts_valid ON contracts(valid,dataset,task,image_count)');db.commit();db.close()
    temp.replace(OUT)
    atomic_json(REPORT,dict(state='completed',total=total,rows=totals,valid_native_contracts=valid,
        invalid_or_unsupported_contracts=total-valid,reasons=reasons,by_task=task_counts,assistant_turn_counts=assistant_counts,
        database=str(OUT),elapsed_seconds=time.time()-started,final_eligibility_frozen=False,
        placeholder_contract=PLACEHOLDER_CONTRACT,literal_image_tag_rows=literal_summary[0],
        literal_image_tags_preserved=literal_summary[1] or 0,
        pending=['exact_context_length_audit','source_and_near_duplicate_resolution','final_group_split_and_support_freeze'],
        original_training_answers_modified=False))


if __name__=='__main__':main()

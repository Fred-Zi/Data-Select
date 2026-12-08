"""Update task/target hashes without decoding or copying image columns."""
import hashlib
import json
from pathlib import Path
import sqlite3
import pyarrow as pa
import pyarrow.parquet as pq
from audit import normalize_code,task_from_code
from runtime import atomic_json

ROOT=Path('/storage/zjs')


def text_records(path,dataset):
    if dataset=='vinci':
        with pa.memory_map(str(path),'r') as f:
            for batch in pa.ipc.open_stream(f):
                yield from batch.select(['assistant_content']).to_pylist()
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=['messages']):
            yield from batch.to_pylist()


def main():
    updates=[]
    for dataset in ('vinci','janus'):
        for marker in sorted((ROOT/'data/manifests'/dataset/'files').glob('*.complete.json')):
            info=json.loads(marker.read_text());db=sqlite3.connect(info['index'])
            changes=[]
            for i,row in enumerate(text_records(Path(info['source']),dataset)):
                answer=row['assistant_content'] if dataset=='vinci' else row['messages'][-1]['content']
                code=normalize_code(answer)
                task=task_from_code(code) if dataset=='vinci' else Path(info['source']).name.split('-')[0]
                changes.append((task,hashlib.sha256(code.encode()).hexdigest(),len(code),i))
                if len(changes)==1000:
                    db.executemany('UPDATE records SET task=?,code_hash=?,code_chars=? WHERE row_index=?',changes);changes.clear()
            if changes:db.executemany('UPDATE records SET task=?,code_hash=?,code_chars=? WHERE row_index=?',changes)
            db.commit()
            info['tasks']=dict(db.execute('SELECT task,COUNT(*) FROM records GROUP BY task'))
            info['target_hash_contract']='final_supervised_assistant_only'
            info['task_classifier']='html_before_inline_svg_v2'
            db.close();atomic_json(marker,info)
            updates.append(dict(file=marker.name,dataset=dataset,rows=info['rows'],tasks=info['tasks']))
            print(dataset,marker.stem,info['tasks'],flush=True)
    atomic_json(ROOT/'res/selection_v2/reports/text_metadata_reindex.json',dict(state='completed',files=updates))


if __name__=='__main__':main()

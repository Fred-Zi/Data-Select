"""Restore exact input message roles/image positions for the same 200 audit IDs."""
from collections import defaultdict
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/visibility/real_audit_200_v2')


def main():
    manifest=json.loads((ROOT/'manifest.json').read_text());by_source=defaultdict(dict)
    for sample in manifest['examples']:by_source[(sample['dataset'],sample['source'])][sample['row_index']]=sample
    for (dataset,path),wanted in by_source.items():
        if dataset=='vinci':
            with pa.memory_map(path,'r') as f:
                batches=list(pa.ipc.open_stream(f))
        else:batches=pq.ParquetFile(path).iter_batches(batch_size=512,columns=['messages'])
        offset=0
        for batch in batches:
            for index,sample in wanted.items():
                if not offset<=index<offset+len(batch):continue
                sliced=batch.slice(index-offset,1)
                if dataset=='vinci':
                    row=sliced.select(['user_content','assistant_content']).to_pylist()[0]
                    messages=[dict(role='user',content=row['user_content']),dict(role='assistant',content=row['assistant_content'])]
                else:messages=sliced.to_pylist()[0]['messages']
                assert messages[-1]['role']=='assistant' and messages[-1]['content']==sample['code']
                prefill=messages[:-1]
                assert sum(m['content'].count('<image>') for m in prefill)==sample['input_images']
                sample['prefill_messages']=prefill
                atomic_json(Path(sample['output'])/'sample.json',sample)
            offset+=len(batch)
            if offset>max(wanted):break
        print('prefill_restored',dataset,Path(path).name,len(wanted),flush=True)
    assert all('prefill_messages' in s for s in manifest['examples'])
    atomic_json(ROOT/'manifest.json',manifest)


if __name__=='__main__':main()

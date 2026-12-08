"""Pick diagnostic samples from the FULL Vinci Arrow files, never old450k ranks."""
from collections import Counter
import io
import json
from pathlib import Path
import random

import pyarrow as pa
from PIL import Image
from audit import task_from_code
from runtime import atomic_json

ROOT=Path('/storage/zjs')


def main():
    out=ROOT/'res/selection_v2/visibility/examples'
    out.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    examples=[]
    paths=sorted((ROOT/'data/VinciCoder-1.6M-SFT/train').glob('data-*.arrow'))
    random.Random(42).shuffle(paths)
    for path in paths:
        with pa.memory_map(str(path),'r') as source:
            stream=pa.ipc.open_stream(source)
            batch=next(stream)
            # Stable seed, one first batch per file. Diagnostic sampling only.
            indices=random.Random(path.stem).sample(range(len(batch)),min(12,len(batch)))
            for index in indices:
                row=batch.slice(index,1).to_pylist()[0]
                task=task_from_code(row['assistant_content'])
                if task not in ('python_chart','web','svg') or counts[task]>=8:
                    continue
                name=f'vinci-{task}-{counts[task]:02d}'
                directory=out/name
                directory.mkdir(exist_ok=True)
                with Image.open(io.BytesIO(row['image'])) as im:
                    im.convert('RGB').save(directory/'input.png')
                    width,height=im.size
                spec=dict(id=name,dataset='vinci',source_file=str(path),source_row=index,
                          sampling='seed42_diagnostic_first_batches_not_selection',task=task,
                          prompt=row['user_content'],code=row['assistant_content'],
                          width=width,height=height,output=str(directory),input=str(directory/'input.png'))
                atomic_json(directory/'sample.json',spec)
                examples.append({k:v for k,v in spec.items() if k not in ('prompt','code')})
                counts[task]+=1
                print(name,path.name,index,flush=True)
        if all(counts[k]>=8 for k in ('python_chart','web','svg')):
            break
    atomic_json(out/'manifest.json',dict(state='sampled_pending_render_and_attention',counts=dict(counts),
                                      examples=examples,janus='pending_input_image_contract_and_download'))


if __name__=='__main__':
    main()

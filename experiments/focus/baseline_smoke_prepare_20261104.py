"""Bounded real-data baseline feasibility set; never a performance benchmark."""
import json
import sqlite3
from pathlib import Path
import numpy as np
from native_train_data import NativeRows, SPLIT
from runtime import atomic_json

OUT = Path('/storage/zjs/res/selection_v2/baseline_smoke_20261104')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect('file:'+str(SPLIT)+'?mode=ro', uri=True)
    groups = {'janus': [('demo',1,4),('python_chart',1,4),('web_generate',1,4),
                        ('web_edit',1,4),('manim',0,4)],
              'vinci': [('python_chart',1,5),('web',1,5),('svg',1,5),('latex',1,5)]}
    examples=[]
    for dataset, strata in groups.items():
        meta=[]
        for task, images, number in strata:
            rows=db.execute('SELECT id,record_key,task,full_tokens,prefill_tokens,group_id '
                'FROM samples WHERE dataset=? AND task=? AND image_count=? '
                "AND split='train' AND training_eligible=1 AND full_tokens<=4096 "
                'ORDER BY full_tokens,id LIMIT ?', (dataset,task,images,number)).fetchall()
            assert len(rows)==number, (dataset,task,len(rows))
            meta.extend(rows)
        ids=OUT/(dataset+'_ids.npy'); np.save(ids,np.array([m[0] for m in meta],dtype=np.int64))
        manifest=OUT/(dataset+'_native_manifest.json')
        atomic_json(manifest,dict(dataset=dataset,ids=str(ids),split=str(SPLIT)))
        source=NativeRows(manifest)
        for i,m in enumerate(meta):
            row=source[i]; paths=[]
            for j,im in enumerate(row['images']):
                p=OUT/'images'/f'{m[0]}_{j}.png';p.parent.mkdir(exist_ok=True);im.save(p);paths.append(str(p))
            examples.append(dict(id=m[0],key=m[1],dataset=dataset,task=m[2],
                frozen_full_tokens=m[3],frozen_prefill_tokens=m[4],group_id=m[5],
                split='train',messages=row['messages'],images=paths))
    atomic_json(OUT/'manifest.json',dict(scope='real_train_only_feasibility_not_accuracy',
        sampling='shortest full sequences per predeclared task/modality stratum; <=4096, no truncation',
        max_smoke_full_tokens=4096,formal_training_max_tokens=32768,
        source_split=str(SPLIT),examples=examples))
    print(json.dumps(dict(state='completed',examples=len(examples),output=str(OUT))),flush=True)

if __name__=='__main__':main()

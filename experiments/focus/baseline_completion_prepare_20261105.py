"""Prepare disjoint train subsets and group-independent frozen dev for IG4."""
import json
from pathlib import Path
import sqlite3
import numpy as np
from adapter import decode_image
from native_train_data import NativeRows, SPLIT
from runtime import atomic_json

OUT = Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'images').mkdir(exist_ok=True)
    db = sqlite3.connect('file:'+str(SPLIT)+'?mode=ro', uri=True)
    result = {}
    for dataset, tasks in [('janus', ['python_chart','web_generate']), ('vinci', ['python_chart','web'])]:
        selected = []
        groups = set()
        for task in tasks:
            rows = db.execute("SELECT id,record_key,task,full_tokens,prefill_tokens,group_id FROM samples "
                "WHERE dataset=? AND task=? AND split='train' AND training_eligible=1 "
                "AND image_count=1 AND full_tokens<=4096 ORDER BY full_tokens,id LIMIT 3000", (dataset,task)).fetchall()
            take = []
            for row in rows:
                if row[5] not in groups:
                    groups.add(row[5]); take.append(row)
                if len(take) == 90:
                    break
            assert len(take) == 90, (dataset,task,len(take))
            selected.extend(take)
        ids = OUT/(dataset+'_ids.npy')
        np.save(ids, np.array([s[0] for s in selected], dtype=np.int64))
        manifest = OUT/(dataset+'_native_manifest.json')
        atomic_json(manifest, dict(dataset=dataset, ids=str(ids), split=str(SPLIT)))
        reader = NativeRows(manifest)
        train = []
        for i, meta in enumerate(selected):
            row = reader[i]
            path = OUT/'images'/f'{meta[0]}.png'
            row['images'][0].save(path)
            train.append(dict(id=meta[0],key=meta[1],dataset=dataset,task=meta[2],
                frozen_full_tokens=meta[3],frozen_prefill_tokens=meta[4],group_id=meta[5],
                split='train',messages=row['messages'],images=[str(path)]))
        dev = []
        for task in tasks:
            rows = db.execute("SELECT id,record_key,source,row_index,full_tokens,prefill_tokens,group_id FROM samples "
                "WHERE dataset=? AND task=? AND split='dev' AND training_eligible=1 AND image_count=1 "
                "AND full_tokens<=4096 ORDER BY full_tokens,id LIMIT 100", (dataset,task)).fetchall()
            take = []
            for row in rows:
                if row[6] not in groups:
                    take.append(row); groups.add(row[6])
                if len(take) == 2:
                    break
            assert len(take) == 2
            for j, (sid,key,source,index,full,pre,group) in enumerate(take):
                raw = reader._read(source,index,dataset)
                messages = raw['messages'] if dataset == 'janus' else [dict(role='user',content=raw['user_content']),dict(role='assistant',content=raw['assistant_content'])]
                image = raw['images'][0] if dataset == 'janus' else raw['image']
                path = OUT/'images'/f'dev_{sid}.png'
                decode_image(image).save(path)
                dev.append(dict(id=sid,key=key,dataset=dataset,task=task,frozen_full_tokens=full,
                    frozen_prefill_tokens=pre,group_id=group,split='dev',
                    purpose='label_calibration' if j == 0 else 'post_selection_audit',
                    messages=messages,images=[str(path)]))
        # Thirty disjoint, equal-size train subsets, balanced over the two tasks.
        rng = np.random.default_rng(42)
        per_task = [rng.permutation([i for i,s in enumerate(train) if s['task']==t]).reshape(30,3) for t in tasks]
        subsets = [np.concatenate([x[i] for x in per_task]).tolist() for i in range(30)]
        assert sorted(sum(subsets, [])) == list(range(180))
        assert {s['group_id'] for s in train}.isdisjoint({s['group_id'] for s in dev})
        result[dataset] = dict(train=train,dev=dev,subsets=subsets)
        print(dataset, len(train), len(dev), flush=True)
    atomic_json(OUT/'instruction_manifest.json', dict(datasets=result,
        contract='train-only 180 per pool, 90 shortest unique frozen groups per each of two tasks; 30 disjoint task-balanced subsets of6; four frozen dev groups; no test',
        adaptations=['bounded 4096-token feasibility cohort, not the production 32K pool',
                     'task-balanced random partition instead of original K-means++ quality-label partitions',
                     'post-selection audit dev rows excluded from quality labels and feature fitting']))


if __name__ == '__main__':
    main()

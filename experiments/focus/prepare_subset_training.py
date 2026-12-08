"""Deterministic10% Random baseline from each entire eligible frozen train pool."""
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3

import numpy as np
from baselines import largest_remainder
from image_budget import configure_training_environment
from native_train_data import ROOT, SPLIT, NativeRows, EncodedRows
from runtime import atomic_json

OUT=ROOT/'data/manifests/training_10pct_20261101'
CODE=ROOT/'code/selection_v2'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    policy=json.loads((CODE/'resource_policy.json').read_text())
    assert policy['allowed_training_fraction']==0.1
    db=sqlite3.connect('file:'+str(SPLIT)+'?mode=ro',uri=True)
    frozen=json.loads(SPLIT.with_name('manifest.json').read_text())
    manifests=[]
    for dataset in ['janus','vinci']:
        where="dataset=? AND split='train' AND training_eligible=1"
        counts={(task,bool(images),bool(scal)):n for task,images,scal,n in db.execute(
            'SELECT task,image_count>0,scal_native_supported,COUNT(*) FROM samples WHERE '+where+
            ' GROUP BY task,image_count>0,scal_native_supported',(dataset,))}
        total=sum(counts.values());budget=total//10
        assert total==frozen['pools'][dataset]['train_candidate_N']
        quotas=largest_remainder(counts,budget);heaps={key:[] for key in counts}
        for sid,key,task,images,scal in db.execute(
                'SELECT id,record_key,task,image_count,scal_native_supported FROM samples WHERE '+where,(dataset,)):
            group=(task,bool(images),bool(scal));quota=quotas[group]
            if not quota:continue
            rank=int.from_bytes(hashlib.sha256(('random42:'+key).encode()).digest(),'big')
            item=(-rank,-sid);heap=heaps[group]
            if len(heap)<quota:heapq.heappush(heap,item)
            elif item>heap[0]:heapq.heapreplace(heap,item)
        assert all(len(heaps[k])==quotas[k] for k in counts)
        ids=np.array(sorted(-sid for heap in heaps.values() for rank,sid in heap),dtype=np.int32)
        assert len(ids)==budget and len(np.unique(ids))==budget
        path=OUT/f'{dataset}_random10_ids.npy';np.save(path,ids)
        value=dict(dataset=dataset,method='Random-10pct',fraction=0.1,records=budget,pool_records=total,
            ids=str(path),ids_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),split=str(SPLIT),
            frozen_split_sha256=frozen['database_sha256'],seed=42,epochs=2,
            output_dir=str(ROOT/f'res/selection_v2/training/{dataset}_random10_seed42_20261101'),
            training_protocol=str(CODE/'training_protocol_20261030.json'),
            resource_policy=str(CODE/'resource_policy.json'),
            ranking='Ascending sha256(random42:+record_key), per stratum; no model/test scores',
            strata=[dict(task=k[0],input_image_present=k[1],native_scal_support=k[2],pool=counts[k],selected=quotas[k]) for k in sorted(counts)],
            scope='Random10% baseline; not Focus/PRISM and not final common-focus-support-controlled comparison',
            common_focus_support='Per-record support IDs pending; no support state or human acceptance fabricated',
            protocol_override='User explicitly corrected training fraction to10%;100% reference withdrawn',
            no_source_answers_rewritten=True)
        manifest=OUT/f'{dataset}_random10.json';atomic_json(manifest,value);manifests.append(manifest)
        print('subset_ready',dataset,total,budget,flush=True)
    configure_training_environment()
    from swift.model import get_model_processor
    from swift.template import get_template
    _,processor=get_model_processor('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',model_type='qwen3_vl',load_model=False,download_model=False)
    template=get_template(processor,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise')
    template.set_mode('train');checked=[]
    for manifest in manifests:
        rows=NativeRows(manifest);encoded=EncodedRows(rows,template)
        db.execute('CREATE TEMP TABLE selected(id INTEGER PRIMARY KEY)')
        db.executemany('INSERT INTO selected VALUES(?)',((int(i),) for i in rows.ids))
        count=db.execute("SELECT COUNT(*) FROM samples s JOIN selected i ON s.id=i.id WHERE s.split='train' AND s.training_eligible=1 AND s.dataset=?",(rows.manifest['dataset'],)).fetchone()[0]
        assert count==len(rows)
        keys={int(rows.ids[0]),int(rows.ids[-1])}
        keys.update(i for i, in db.execute('SELECT MIN(s.id) FROM samples s JOIN selected i ON s.id=i.id GROUP BY s.task,s.image_count'))
        keys.add(db.execute('SELECT s.id FROM samples s JOIN selected i ON s.id=i.id ORDER BY full_tokens DESC LIMIT 1').fetchone()[0])
        for sid in sorted(keys):
            index=int(np.searchsorted(rows.ids,sid));assert int(rows.ids[index])==sid
            e=encoded[index];checked.append(dict(dataset=rows.manifest['dataset'],id=sid,tokens=len(e['input_ids'])))
            print('validated_selected_row',rows.manifest['dataset'],sid,len(e['input_ids']),flush=True)
        db.execute('DROP TABLE selected')
    names=['native_train_data.py','train_subset.py','prepare_subset_training.py']
    scripts={n:hashlib.sha256((CODE/n).read_bytes()).hexdigest() for n in names}
    atomic_json(OUT/'native_loader_validation.json',dict(state='passed',examples=checked,scripts=scripts,
        fraction=0.1,selection_count_and_eligible_train_ids_verified=True,
        scope='Actual selected train rows; CPU full-length, supervision and image-grid checks; no optimizer steps'))
    for manifest in manifests:
        dataset=json.loads(manifest.read_text())['dataset']
        job=dict(kind='gpu',gpus=1,min_free_gib=20,depends_on=['350_prepare_random10_training'],
            argv=['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',str(CODE/'train_subset.py'),'--manifest',str(manifest)],
            monitor_stall_seconds=43200,env={'IMAGE_MIN_TOKEN_NUM':'64','IMAGE_MAX_TOKEN_NUM':'1024'})
        atomic_json(ROOT/f'res/selection_v2/runs/queue/360_train_random10_{dataset}.json',job)


if __name__=='__main__':main()

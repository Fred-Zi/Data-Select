"""CPU preparation and true native encoding acceptance, no duplicated images."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from runtime import atomic_json
from native_train_data import ROOT, SPLIT, NativeRows, EncodedRows
from image_budget import configure_training_environment

OUT=ROOT/'data/manifests/training_launch_20261101'
CODE=ROOT/'code/selection_v2'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect('file:'+str(SPLIT)+'?mode=ro',uri=True)
    frozen=json.loads(SPLIT.with_name('manifest.json').read_text())
    manifests=[]
    for dataset in ['janus','vinci']:
        ids=np.fromiter((r[0] for r in db.execute("SELECT id FROM samples WHERE dataset=? AND split='train' AND training_eligible=1 ORDER BY id",(dataset,))),dtype=np.int32)
        assert len(ids)==frozen['pools'][dataset]['train_candidate_N']
        path=OUT/f'{dataset}_full_ids.npy';np.save(path,ids)
        value=dict(dataset=dataset,method='Full-Data-LoRA-reference',fraction=1,records=len(ids),ids=str(path),
            ids_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),split=str(SPLIT),
            frozen_split_sha256=frozen['database_sha256'],
            output_dir=str(ROOT/f'res/selection_v2/training/{dataset}_full_seed42_20261101'),
            seed=42,epochs=2,training_protocol=str(CODE/'training_protocol_20261030.json'),
            resource_policy=str(CODE/'resource_policy.json'),
            authorization='User requested starting experiments and training; full-data reference uses no visibility scores',
            scope='Full-data reference only; no claim10% selection or human region acceptance',
            scientific_gates=dict(global_split_frozen=True,training_protocol_validated=True,
                visibility_real_200_reviewed=False,visibility_not_used_for_full_data_reference=True))
        manifest=OUT/f'{dataset}_full.json';atomic_json(manifest,value);manifests.append(manifest)
    configure_training_environment()
    from swift.model import get_model_processor
    from swift.template import get_template
    _,processor=get_model_processor('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',model_type='qwen3_vl',load_model=False,download_model=False)
    template=get_template(processor,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise')
    template.set_mode('train')
    checked=[]
    for manifest in manifests:
        rows=NativeRows(manifest);encoded=EncodedRows(rows,template)
        # First, last, each task/modality, and the longest eligible native row.
        keys={int(rows.ids[0]),int(rows.ids[-1])}
        dataset=rows.manifest['dataset']
        for sid, in db.execute("SELECT MIN(id) FROM samples WHERE dataset=? AND split='train' AND training_eligible=1 GROUP BY task,image_count",(dataset,)):keys.add(sid)
        keys.add(db.execute("SELECT id FROM samples WHERE dataset=? AND split='train' AND training_eligible=1 ORDER BY full_tokens DESC LIMIT 1",(dataset,)).fetchone()[0])
        for sid in sorted(keys):
            index=int(np.searchsorted(rows.ids,sid));assert int(rows.ids[index])==sid
            e=encoded[index];checked.append(dict(dataset=dataset,id=sid,tokens=len(e['input_ids'])))
            print('validated_native_train_row',dataset,sid,len(e['input_ids']),flush=True)
    scripts={n:hashlib.sha256((CODE/n).read_bytes()).hexdigest() for n in ['native_train_data.py','train_full_reference.py','prepare_reference_training.py']}
    atomic_json(OUT/'native_loader_validation.json',dict(state='passed',examples=checked,
        scope='Real training rows; exact frozen full/prefill tokens and image grids; CPU only',
        corpus_rows_trained=0,scripts=scripts))
    for manifest in manifests:
        dataset=json.loads(manifest.read_text())['dataset']
        job=dict(kind='gpu',gpus=1,min_free_gib=20,depends_on=['300_prepare_full_reference_training'],
            argv=['/storage/zjs/environ/conda-envs/ms-swift-env/bin/python','-u',str(CODE/'train_full_reference.py'),'--manifest',str(manifest)],
            monitor_stall_seconds=43200,env={'IMAGE_MIN_TOKEN_NUM':'64','IMAGE_MAX_TOKEN_NUM':'1024'})
        atomic_json(ROOT/f'res/selection_v2/runs/queue/310_train_full_reference_{dataset}.json',job)


if __name__=='__main__':main()

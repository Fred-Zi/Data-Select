"""Export audited selections in the repository's frozen native-ID manifest format."""
import json
from pathlib import Path
import sqlite3
import numpy as np
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
SPLIT=Path('/storage/zjs/data/manifests/global_v2/frozen_20261030/split.sqlite')


def main():
    audit=json.loads((OUT/'audit.json').read_text())
    assert audit['state']=='completed'
    db=sqlite3.connect('file:'+str(SPLIT)+'?mode=ro',uri=True)
    exports=[]
    for dataset,data in audit['datasets'].items():
        for method,record in data['methods'].items():
            ids=record['selected_ids']
            assert len(ids)==len(set(ids))==18
            for sid in ids:
                row=db.execute('SELECT dataset,split,training_eligible FROM samples WHERE id=?',(sid,)).fetchone()
                assert row==(dataset,'train',1),(sid,row)
            ids_path=OUT/f'{dataset}_{method}_selected_ids.npy'
            np.save(ids_path,np.array(ids,dtype=np.int64))
            path=OUT/f'{dataset}_{method}_native_manifest.json'
            atomic_json(path,dict(dataset=dataset,ids=str(ids_path),split=str(SPLIT),
                selection_scope='bounded180-row image/code feasibility cohort;18 selected',
                production_full_pool_selection=False,method=method,candidate_count=180,selected_count=18))
            exports.append(dict(dataset=dataset,method=method,manifest=str(path),selected_count=18))
    atomic_json(OUT/'native_export.json',dict(state='completed',exports=exports,
        validation='all6 selections contain18 unique eligible frozen train IDs; scope is bounded cohort only'))
    print(json.dumps(dict(state='completed',manifests=len(exports))),flush=True)


if __name__=='__main__':main()

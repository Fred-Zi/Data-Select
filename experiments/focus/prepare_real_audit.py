"""Deterministic 200-record real audit across BOTH complete source manifests.

Audit examples are not a benchmark or selected training subset. SQL priorities
scan only small indices, then retrieve the selected original records lazily.
"""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from adapter import canonical_prefill
from audit import records
from runtime import atomic_json

ROOT=Path('/storage/zjs')
QUOTAS={'vinci':{'python_chart':40,'web':40,'svg':20},
        'janus':{'web_generate':30,'demo':30,'web_edit':20,'python_chart':10,'svg':10}}


def priority(sample_id):return hashlib.sha256(('real-audit-42:'+sample_id).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'res/selection_v2/visibility/real_audit_200')
    args=parser.parse_args();out=args.output
    if (out/'manifest.json').exists():raise ValueError('Existing audit manifest preserved; choose a distinct --output directory')
    out.mkdir(parents=True,exist_ok=True)
    picked=[]
    for dataset,quotas in QUOTAS.items():
        candidates=defaultdict(list)
        markers=list((ROOT/'data/manifests'/dataset/'files').glob('*.complete.json'))
        expected=160 if dataset=='vinci' else 22
        if len(markers)!=expected:raise ValueError(f'{dataset}: audit requires all {expected} source file indices')
        expected_rows=1507981 if dataset=='vinci' else 803101
        if sum(json.loads(p.read_text())['rows'] for p in markers)!=expected_rows:
            raise ValueError(f'{dataset}: full source row counts must be verified before new sampling')
        for marker in markers:
            info=json.loads(marker.read_text());db=sqlite3.connect(info['index'])
            db.create_function('priority',1,priority,deterministic=True)
            for task,quota in quotas.items():
                rows=db.execute('SELECT row_index,sample_id,priority(sample_id) FROM records WHERE task=? ORDER BY priority(sample_id) LIMIT ?', (task,quota)).fetchall()
                candidates[task].extend(dict(dataset=dataset,task=task,row_index=i,sample_id=s,priority=p,source=info['source']) for i,s,p in rows)
            db.close()
        for task,quota in quotas.items():
            chosen=sorted(candidates[task],key=lambda c:c['priority'])[:quota]
            if len(chosen)!=quota:raise ValueError(f'Insufficient real audit stratum {dataset}/{task}')
            picked.extend(chosen)
    assert len(picked)==200
    by_source=defaultdict(dict)
    for number,spec in enumerate(picked):
        spec['id']=f'{number:03d}-{spec["dataset"]}-{spec["task"]}'
        by_source[(spec['dataset'],spec['source'])][spec['row_index']]=spec
    examples=[]
    for (dataset,source),wanted in by_source.items():
        for index,record in enumerate(records(Path(source),dataset)):
            if index not in wanted:continue
            spec=wanted[index];directory=out/spec['id'];directory.mkdir(exist_ok=True)
            try:
                conversation,images,answer=canonical_prefill(record,dataset)
                spec.update(input_images=len(images),message_contract='verified',output=str(directory),code=answer,
                            prompt='\n'.join(part['text'] for m in conversation for part in m['content'] if part['type']=='text'))
                spec['prefill_messages']=([dict(role='user',content=record['user_content'])] if dataset=='vinci'
                                          else record['messages'][:-1])
                if len(images)==1:
                    image=images[0];image.save(directory/'input.png')
                    spec.update(width=image.width,height=image.height,input=str(directory/'input.png'))
                    render_task={'web_generate':'web','web_edit':'web','demo':'web'}.get(spec['task'],spec['task'])
                    spec['source_task']=spec['task'];spec['task']=render_task
                    # The renderer verifies an input-code candidate for edits;
                    # source_mapping never supplies the edited target as a candidate.
                else:
                    atomic_json(directory/'render_status.json',dict(state='no_single_verified_input_image',focus_support='common_branch',input_images=len(images)))
                atomic_json(directory/'sample.json',spec)
            except Exception as exc:
                spec.update(output=str(directory),message_contract='failed',error=type(exc).__name__+':'+str(exc)[:300])
                atomic_json(directory/'render_status.json',dict(state='input_contract_failed',focus_support='common_branch',error=spec['error']))
            examples.append(spec)
            print(spec['id'],spec.get('input_images'),flush=True)
            if index>=max(wanted):break
    atomic_json(out/'manifest.json',dict(state='200_sampled_pending_visibility_review',examples=examples,
                       source_quotas=QUOTAS,seed=42,review_complete=False))


if __name__=='__main__':main()

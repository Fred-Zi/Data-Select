"""Isolated follow-up outputs; every GPU start and pair respects the 100 GiB gate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch
from layer_study import Study, MODEL
from runtime import atomic_json

BASE=Path('/storage/zjs/res/selection_v2/layers/nonhuman_v1')


def disk_gate(root):
    if shutil.disk_usage(root).free<100*1024**3:
        raise RuntimeError('GPU disk gate: require >=100 GiB free; no threshold override')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--mode',choices=['generate','teacher'],required=True)
    ap.add_argument('--layer',type=int,default=-1)
    ap.add_argument('--max-new',type=int,default=8192)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    args=ap.parse_args()
    assert 0<=args.shard<args.shards
    assert 2048<args.max_new<=16384
    args.root.mkdir(parents=True,exist_ok=True);disk_gate(args.root)
    controls=json.loads((BASE/'controls.json').read_text());assert controls['state']=='passed'
    data=json.loads(args.manifest.read_text())
    assert data['state']=='completed'
    if data.get('split')=='test':
        frozen=json.loads((args.root/'frozen_test_protocol.json').read_text())
        assert frozen['state']=='frozen'
        assert frozen['test_manifest_sha256']==hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        assert args.layer<0 or args.layer in frozen['test_layers']
        assert args.max_new==frozen['max_new_tokens']
        for name,digest in frozen['scripts'].items():
            assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest,'Frozen implementation changed'
    provenance=dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        study_sha256=hashlib.sha256(Path(__file__).with_name('layer_study.py').read_bytes()).hexdigest(),
        max_new_tokens=args.max_new,model=MODEL)
    torch.manual_seed(42)
    study=Study()
    run='teacher' if args.mode=='teacher' else 'generations/'+('baseline' if args.layer<0 else f'layer_{args.layer:02d}')
    folder=args.root/run;folder.mkdir(parents=True,exist_ok=True)
    for pair in data['pairs'][args.shard::args.shards]:
        disk_gate(args.root)
        for recipient,donor in [('a','b'),('b','a')]:
            out=folder/f"{pair['id']}_{recipient}.json"
            if out.exists():
                assert json.loads(out.read_text())['provenance']==provenance
                continue
            x=study.inputs(pair[recipient]['image'],pair['task'])
            d=study.inputs(pair[donor]['image'],pair['task'])
            assert torch.equal(x['input_ids'],d['input_ids'])
            assert torch.equal(x['image_grid_thw'],d['image_grid_thw'])
            assert x['input_ids'].shape[1]+args.max_new<=32768
            cap=study.capture(d) if args.mode=='teacher' or args.layer>=0 else None
            result=dict(pair=pair['id'],task=pair['task'],attribute=pair['attribute'],
                recipient=recipient,donor=donor,layer=args.layer,provenance=provenance,
                scope=data.get('scope'),template_family=pair.get('template_family'),
                scene_family=pair.get('scene_family'),split=data.get('split'))
            if args.mode=='generate':
                result.update(study.generate(x,cap,args.layer if args.layer>=0 else None,args.max_new))
                result.update(max_new_tokens=args.max_new,grid=x['image_grid_thw'].tolist(),model=MODEL,
                    code_sha256=hashlib.sha256(result['text'].encode()).hexdigest())
            else:
                codes=[Path(pair[s]['code']).read_text() for s in [recipient,donor]]
                spans=[pair[s]['attribute_span'] for s in [recipient,donor]]
                assert codes[0][:spans[0][0]]==codes[1][:spans[1][0]]
                assert codes[0][spans[0][1]:]==codes[1][spans[1][1]:]
                baseline=[study.candidate_logprob(x,c,s)[0] for c,s in zip(codes,spans)]
                layers=[]
                for layer in range(36):
                    with study.patch(cap,layer=layer):
                        scores=[study.candidate_logprob(x,c,s)[0] for c,s in zip(codes,spans)]
                    layers.append(dict(layer=layer,recipient_logprob=scores[0],donor_logprob=scores[1],
                        donor_preference_change=(scores[1]-scores[0])-(baseline[1]-baseline[0])))
                result.update(baseline=baseline,layers=layers,
                    early_policy='0..2 replace remaining donor deepstack; exploratory only',
                    metric='teacher-forced attribute log-prob; not image/text generation metrics')
            atomic_json(out,result)
            print(json.dumps(dict(pair=pair['id'],recipient=recipient,layer=args.layer,mode=args.mode,
                tokens=result.get('tokens'),truncated=result.get('truncated'),time=time.time())),flush=True)


if __name__=='__main__':main()

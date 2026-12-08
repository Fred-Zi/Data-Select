"""Resume the missing frozen test shard with an independently audited head shape.

The original BF16 scorer, manifests, dev peaks and statistics remain immutable.
Only the reference control uses the same output-position selection as the probe.
"""
import argparse
from pathlib import Path
import time

import torch

from runtime import atomic_json
from vfl_fine_gpu import FineVFL, ROOT, HERE, read, sha


def controls(vfl,pair,shard):
    branches=[]
    for side in ['a','b']:
        code=Path(pair[side]['code']).read_text()[:pair[side]['attribute_span'][1]]
        x,cs,ce,pos=vfl.inputs(pair['a']['image'],pair['task'],code)
        branches.append((x,cs,ce,pos,x['input_ids'][0,cs:ce].tolist()))
    a,b=[branch[-1] for branch in branches];common=0
    while common<min(len(a),len(b)) and a[common]==b[common]:common+=1
    assert common<min(len(a),len(b))
    comparisons=[]
    for candidate,(x,cs,ce,pos,ids) in zip(['a','b'],branches):
        base=vfl.forward(x,cs,ce,pos,capture_all=True)
        custom=vfl.score(base['hidden'][35],ids,common)
        selected=torch.arange(cs-1+common,ce-1,device=vfl.device)
        with torch.inference_mode():
            logits=vfl.model(**x,use_cache=False,logits_to_keep=selected).logits[0].float()
            expected=x['input_ids'][0,cs+common:ce]
            logp=logits.log_softmax(-1).gather(1,expected[:,None])[:,0]
        assert abs(custom['sum_logprob']-float(logp.sum()))<.01,(custom,float(logp.sum()))
        assert max(abs(a-b) for a,b in zip(custom['token_logprobs'],logp.cpu().tolist()))<.01
        comparisons.append(dict(candidate=candidate,scored_tokens=len(expected),custom=custom['sum_logprob'],
                                matched_shape_direct=float(logp.sum())))
        if candidate=='a':
            for layer in range(36):
                swapped=vfl.forward(x,cs,ce,pos,boundary=layer,donor=base)
                assert torch.equal(swapped['hidden'][layer],base['hidden'][layer])
                assert torch.equal(swapped['hidden'][35],base['hidden'][35])
                del swapped
        del base,logits
    atomic_json(ROOT/'controls'/f'test_recovery_{shard}.json',dict(state='passed',
        pair=pair['id'],matched_shape_causal_logprob=comparisons,self_swap_all36_exact=True,
        numeric_audit_sha256=sha(ROOT/'numeric_audit.json'),wrapper_sha256=sha(__file__)))


def run(shard,shards):
    audit=read(ROOT/'numeric_audit.json')
    assert audit['state']=='diagnosed' and audit['final_normalized_hidden_max_error']==0
    protocol=read(ROOT/'protocol.json')
    for filename,digest in protocol['scripts'].items():assert sha(HERE/filename)==digest
    assert read(ROOT/'dev_frozen.json')['protocol_sha256']==sha(ROOT/'protocol.json')
    assert sha(__file__)==read(ROOT/'numeric_recovery.json')['wrapper_sha256']
    vfl=FineVFL(); first=True
    # Keep the exact original failed parity. Repartition only execution, not samples.
    pairs=read(ROOT/'test_manifest.json')['pairs'][::2][shard::shards]
    for pair in pairs:
        for side in ['a','b']:
            out=ROOT/'test/rows'/f"{pair['id']}_{side}.json"
            if out.exists():
                assert read(out)['provenance']['protocol_sha256']==sha(ROOT/'protocol.json')
                continue
            if first:controls(vfl,pair,shard);first=False
            started=time.time();row=vfl.scan_direction(pair,side)
            row.update(seconds=time.time()-started,
                control_recovery=dict(wrapper_sha256=sha(__file__),numeric_audit_sha256=sha(ROOT/'numeric_audit.json'),
                                      fine_scorer_unchanged=True))
            atomic_json(out,row)
            print('test recovery',shard,pair['id'],side,f"{row['seconds']:.1f}s",flush=True)


def setup():
    queue=ROOT.parents[1]/'runs/queue';status=queue.parent/'status'
    failed=read(status/'541_fine_test_0.json');assert failed['state']=='failed'
    old=queue/'551_fine_report.json'
    archive=queue.parent/'withdrawn_fine_numeric_control_20261104';archive.mkdir(exist_ok=True)
    if old.exists():
        assert not (status/old.name).exists()
        old.rename(archive/old.name)
    jobs=[]
    py='/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
    def submit(name,kind,args,deps):
        spec=dict(kind=kind,min_free_gib=20,monitor_stall_seconds=7200,depends_on=deps,argv=[py,'-u',*args])
        if kind=='gpu':spec['gpus']=1
        path=queue/(name+'.json')
        if path.exists():assert read(path)==spec
        else:atomic_json(path,spec)
        jobs.append(name)
    gpu=[]
    for shard in range(4):
        name=f'571_fine_test_recovery_{shard}';gpu.append(name)
        submit(name,'gpu',[str(Path(__file__).resolve()),'--mode','run','--shard',str(shard),'--shards','4'],
               ['560_fine_numeric_audit','541_fine_test_1'])
    submit('581_fine_report','cpu',[str(HERE/'vfl_fine_cpu.py'),'--mode','report'],gpu+['511_fine_existing_outputs'])
    atomic_json(ROOT/'numeric_recovery.json',dict(timestamp=time.time(),
        reason='Original full-sequence model-head control failed0.01 summed-logprob agreement before scoring parity0',
        original_failure=failed,original_failure_preserved=True,
        required_audit='Final normalized hidden states identical; independent matched-shape head agrees at original tolerance',
        changed='Reference control output projection shape and execution sharding only',
        unchanged=['original scorer','BF16 precision','36-layer swap','data','dev frozen peaks','test denominator','statistical tests'],
        acceptance_tolerance=.01,wrapper_sha256=sha(__file__),jobs=jobs))
    print('Queued',jobs,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['setup','run'],required=True)
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=4)
    args=ap.parse_args()
    setup() if args.mode=='setup' else run(args.shard,args.shards)

"""Dev-stage amendment before any test outcomes; retain and zero model failures.

The original dev and failed freeze are preserved. This is an amended test,
not an assertion that the original no-dev-truncation gate passed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import layer_followup as f
from runtime import atomic_json

ORIGINAL=Path('/storage/zjs/res/selection_v2/layers/template_disjoint_v2')
ROOT=ORIGINAL.with_name('template_disjoint_v3')
CODE=Path(__file__).resolve().parent
PY='/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
QUEUE=Path('/storage/zjs/res/selection_v2/runs/queue')
NAMES=['layer_followup.py','layer_followup_gpu.py','layer_followup_data.py',
       'layer_study.py','layer_study_cpu.py','layer_test_gpu_v3.py','layer_test_launch_v3.py']


def hashes():return {n:f.sha(CODE/n) for n in NAMES}


def bind():
    f.DATA=ROOT;f.DEV=ROOT/'dev';f.TEST=ROOT/'test'
    f.code_hashes=hashes;f.publish_progress=lambda:None


def normalize_failure(row):
    if row['truncated']:
            row.setdefault('original_render_state',row['render_state'])
            row['render_state']='truncated_protocol_failure'
            row['failure_policy']='dev amendment v3: all truncated outputs zero, no exclusions'
            for side in ['a','b']:row[side]={m:0. for m in f.METRICS}
    return row


def zero_truncations(root,run):
    for row in f.eval_rows(root,run):
        if row['truncated']:
            row=normalize_failure(row)
            atomic_json(Path(root)/'evaluations'/run/f"{row['pair']}_{row['recipient']}.json",row)


def submit(name,kind,argv,deps=()):
    spec=dict(kind=kind,min_free_gib=20,depends_on=list(deps),
        argv=[PY,'-u',*map(str,argv)],monitor_stall_seconds=7200)
    if kind=='gpu':spec['gpus']=1
    f.immutable(QUEUE/(name+'.json'),spec)


def launch():
    ROOT.mkdir(parents=True,exist_ok=True)
    assert not list((ROOT/'test/generations').rglob('*.json'))
    assert not (ORIGINAL/'frozen_test_protocol.json').exists()
    assert not list((ORIGINAL/'test/generations').rglob('*.json'))
    original=f.read(ORIGINAL/'preregistered_design.json')
    assert all(f.sha(CODE/n)==digest for n,digest in original['scripts'].items())
    for split in ['dev','test']:
        value=f.read(ORIGINAL/f'{split}_manifest.json')
        f.immutable(ROOT/f'{split}_manifest.json',value)
        f.immutable(ROOT/split/'pairs/manifest.json',value)
    short=f.read(ORIGINAL/'candidate_shortlist.json');layers=short['layers']
    manifest=f.read(ROOT/'dev_manifest.json')
    runs=['baseline',*[f'layer_{l:02d}' for l in layers]]
    evidence={}
    for run in runs:
        for row in f.complete_rows(ORIGINAL/'dev',run,manifest):
            name=f"{row['pair']}_{row['recipient']}.json"
            old=ORIGINAL/'dev/evaluations'/run/name
            evidence[str(old)]=f.sha(old)
            f.immutable(ROOT/'dev/evaluations'/run/name,normalize_failure(row))
        zero_truncations(ROOT/'dev',run)
    amendment=dict(state='dev_stage_amendment_before_test',timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        original_preregistration_sha256=f.sha(ORIGINAL/'preregistered_design.json'),
        reason='One of1536 dev generations repeats CSS and reaches8192; original freeze stopped as designed',
        revised_rule='A dev truncation is a model failure scored0 on every metric, retained in denominator; it does not prevent running independent test',
        test_failure_policy='Every truncated test generation is also zero on all metrics and retained; original test decision additionally still requires zero truncations to confirm separation',
        generation_unchanged='Greedy,8192 tokens, same prompt/model/prefill patch; no repetition penalty or selective rerun',
        inference_unchanged='Fixed M18; D chosen by dev text-F1; template-cluster inference, Holm3tests, dev scales, minimum effect and donor gain checks',
        resource_policy='User requested20GiB reserve and starting experiments and training; max6 idle GPUs',
        evidence_sha256=evidence,test_outputs_seen=0,
        scope='Controlled synthetic template-disjoint test; dev-amended protocol, not unchanged original preregistration')
    f.immutable(ROOT/'dev_amendment.json',amendment)
    bind();es=f.effects(f.DEV,layers,manifest);representatives={}
    for name,metric in {'clip':'clip_fullcanvas','text':'text_f1','color':'roi_rgb_similarity','position':'note_position'}.items():
        scores={l:float(np.mean(list(f.group_values(es[l],metric,attribute=name if name in ['color','position'] else None).values()))) for l in layers}
        top=max(scores.values());representatives[name]=min(l for l in layers if scores[l]>=top-1e-8)
    scales={}
    for metric in f.METRICS:
        centered=[]
        for layer in layers:
            values=np.array(list(f.group_values(es[layer],metric).values()));centered.extend(values-values.mean())
        value=float(np.sqrt(np.mean(np.square(centered))));scales[metric]=value if value>1e-8 else None
    frozen=dict(state='frozen',timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        protocol_revision='v3-dev-failure-policy-amendment',amendment_sha256=f.sha(ROOT/'dev_amendment.json'),
        dev_manifest_sha256=f.sha(ROOT/'dev_manifest.json'),test_manifest_sha256=f.sha(ROOT/'test_manifest.json'),
        test_layers=sorted({6,18,30,*representatives.values()}),representatives=representatives,
        primary_M=18,primary_D=representatives['text'],scales=scales,max_new_tokens=8192,
        scripts=hashes(),seed=f.SEED,bootstrap_replicates=10000,alpha=.05,
        minimum_standardized_simple_effect=.2,correction='Holm3primary,BH secondary',
        scope=f.SCOPE,test_templates=f.read(ROOT/'test_manifest.json')['templates'],
        dev_metric_evidence_sha256={str(p.relative_to(f.DEV)):f.sha(p) for p in sorted((f.DEV/'evaluations').rglob('*.json'))},
        test_failure_policy='Truncated outputs zero all metrics; no model failure excluded',
        original_no_dev_truncation_gate_passed=False)
    f.immutable(ROOT/'frozen_test_protocol.json',frozen)
    f.immutable(f.TEST/'frozen_test_protocol.json',frozen)
    evaluators=[]
    for layer in [-1,*frozen['test_layers']]:
        run='baseline' if layer<0 else f'layer_{layer:02d}'
        gen='320_layer_v3_test_'+run
        submit(gen,'gpu',[CODE/'layer_test_gpu_v3.py','--root',f.TEST,'--manifest',ROOT/'test_manifest.json',
            '--mode','generate','--layer',layer,'--max-new','8192'])
        ev='330_layer_v3_test_eval_'+run;evaluators.append(ev)
        submit(ev,'cpu',[CODE/'layer_test_launch_v3.py','--mode','evaluate','--run',run],[gen])
    submit('340_layer_v3_test_statistics','cpu',[CODE/'layer_test_launch_v3.py','--mode','test-report'],evaluators)
    print(json.dumps(dict(state='test_queued',layers=frozen['test_layers'],representatives=representatives,
        original_gate_passed=False,amendment=str(ROOT/'dev_amendment.json'))),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['launch','evaluate','test-report'],required=True)
    ap.add_argument('--run');a=ap.parse_args()
    if a.mode=='launch':launch();return
    bind()
    if a.mode=='evaluate':
        f.evaluate(f.TEST,a.run);zero_truncations(f.TEST,a.run)
        rows=f.eval_rows(f.TEST,a.run)
        atomic_json(f.TEST/'evaluations'/a.run/'summary.json',dict(run=a.run,n=len(rows),
            rendered=sum(r['render_state']=='rendered' for r in rows),truncated=sum(r['truncated'] for r in rows),
            rows=rows,failure_policy='All model failures including truncation zero; full denominator'))
    else:
        f.test_report();d=f.read(ROOT/'test_results.json');d['protocol_revision']='v3-dev-amended-before-test'
        d['amendment_sha256']=f.sha(ROOT/'dev_amendment.json');atomic_json(ROOT/'test_results.json',d)
        with (ROOT/'test_results.md').open('a') as s:s.write('\n本结果按dev阶段修订的v3方案执行，原dev零截断门未通过；修订在独立test输出产生前冻结。\n')


if __name__=='__main__':main()

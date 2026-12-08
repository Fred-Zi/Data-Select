"""CPU follow-ups: matched cap rerun, dev-only selection, immutable freeze and test.

This controlled synthetic line does not satisfy the natural Janus/Vinci study.
All GPU jobs retain min_free_gib=100. CPU artifacts alone use a 2 GiB floor.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

import layer_study_cpu as cpu
from layer_followup_data import ROOT as DATA, SCOPE, sha
from runtime import atomic_json

CODE=Path(__file__).resolve().parent
OLD=Path('/storage/zjs/res/selection_v2/layers/nonhuman_v1')
CAP=OLD.parent/'pilot_cap8192_v2'
DEV=DATA/'dev';TEST=DATA/'test'
QUEUE=OLD.parents[1]/'runs/queue'
PY='/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
METRICS=['clip_fullcanvas','treebleu','code_bleu','text_f1','note_position',
         'color_hist_intersection','roi_rgb_similarity','text_position_similarity','clip']
MAX_NEW=8192
SEED=20261031


def read(path):return json.loads(Path(path).read_text())


def immutable(path,value):
    path=Path(path)
    if path.exists():assert read(path)==value,f'Immutable artifact changed: {path}'
    else:atomic_json(path,value)


def submit(name,kind,argv,deps=()):
    spec=dict(kind=kind,min_free_gib=100 if kind=='gpu' else 2,
        depends_on=list(deps),argv=[PY,'-u',*map(str,argv)],
        monitor_stall_seconds=3600,
        resource_scope='GPU: original100GiB gate; CPU: bounded artifacts,2GiB floor')
    if kind=='gpu':
        spec['gpus']=1
        spec['monitor_recovery']=dict(idempotent_resume=True,retry_limit=2,backoff_seconds=300,
            transient_patterns=['GPU disk gate: require >=100 GiB free'])
    immutable(QUEUE/(name+'.json'),spec)


def gpu(name,root,manifest,layer=-1,mode='generate',deps=(),shard=0,shards=1):
    submit(name,'gpu',[CODE/'layer_followup_gpu.py','--root',root,'--manifest',manifest,
        '--mode',mode,'--layer',layer,'--max-new',MAX_NEW,'--shard',shard,'--shards',shards],deps)


def cpu_job(name,mode,deps=(),root=None,run=None):
    argv=[CODE/'layer_followup.py','--mode',mode]
    if root is not None:argv+=['--root',root]
    if run is not None:argv+=['--run',run]
    submit(name,'cpu',argv,deps)


def setup():
    CAP.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    validation=read(DATA/'implementation_validation.json')
    assert validation['state']=='passed' and validation['code_sha256']==code_hashes()
    assert read(DATA/'split_audit.json')['state']=='passed'
    assert read(DATA/'reference_sensitivity.json')['state']=='passed'
    assert (DEV/'pairs/manifest.json').exists() and (TEST/'pairs/manifest.json').exists()
    p=read(OLD/'pilot_manifest.json')
    value=dict(state='completed',split='cap_recheck',pairs=p['pairs'],
        scope='Matched original eight synthetic pilot pairs, uniform8192-token rerun')
    immutable(CAP/'manifest.json',value);immutable(CAP/'pairs/manifest.json',value)
    planned=dict(state='preregistered_before_new_GPU_results',date='2026-10-31',
        scope=SCOPE,dev_test_split='Whole template families;4 chart+4web templates per split;96 scenes per split',
        cap_rerun=dict(old=2048,new=MAX_NEW,pairs=8,layers=[-1,6,18,30],directions=2,
            comparisons='Same pair and direction, all matched arms at identical8192 cap; original artifacts preserved'),
        dev_shortlist='Fixed6/18/30 plus four dev-only attribute log-prob maxima over3..35, at most7 layers; no test outcomes',
        final_selection='On dev generated outputs choose CLIP,text,color,position representatives; tie within1e-8 goes to lowest layer; include fixed6/18/30',
        primary=dict(M=18,D='dev text-F1 representative',
            contrasts=['E18(CLIP)-ED(CLIP)','ED(text)-E18(text)','sum of the two dev-standardized contrasts'],
            decision='All three one-sided Holm-adjusted p<.05,95%cluster-bootstrap lower bounds>0; both simple means>=0.2devSD; positive donor gains; no truncation; both tasks positive'),
        grouping='Average directions within scene, equal attributes within template, equal chart/web; resample template clusters within task',
        inference=dict(bootstrap=10000,sign_flip='Enumerate signs over test template clusters; assumes symmetric null paired differences',
            alpha=.05,primary_correction='Holm across3tests',secondary_correction='BH across nonprimary metric contrasts',seed=SEED),
        scale='Dev pooled within-layer template SD, separately for each metric; zero scale => not identifiable',
        generation=dict(model='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',max_new=MAX_NEW,max_context=32768,decode='greedy'),
        test_isolation='No test GPU scoring before frozen_test_protocol.json; no outcome-based test exclusion or re-selection',
        limitations=['Controlled synthetic only; shared renderer scaffolding; only8test template clusters',
            'Text extracted from renderer objects, not OCR or independent human annotations',
            'ROI RGB is a pixel fidelity measure and also responds to misalignment',
            'Original400 natural-source Janus/Vinci pairs remain a separate unfulfilled stage'],
        resources=dict(max_owned_gpus=6,gpu_min_free_gib=100,cpu_asset_max_mib=128,cpu_min_free_gib=2),
        scripts={n:sha(CODE/n) for n in ['layer_followup.py','layer_followup_gpu.py','layer_followup_data.py','layer_study.py','layer_study_cpu.py']})
    immutable(DATA/'preregistered_design.json',planned)
    evaluators=[]
    for i,l in enumerate([-1,6,18,30]):
        run='baseline' if l<0 else f'layer_{l:02d}'
        gen=f'21{i}_layer_cap8192_{run}'
        gpu(gen,CAP,CAP/'manifest.json',l)
        ev=f'21{i}b_layer_cap8192_eval_{run}'
        cpu_job(ev,'evaluate',[gen],CAP,run);evaluators.append(ev)
    cpu_job('218_layer_cap8192_compare','cap-report',evaluators)
    teacher=[]
    for i in range(4):
        name=f'22{i}_layer_v2_dev_teacher';teacher.append(name)
        gpu(name,DEV,DATA/'dev_manifest.json',mode='teacher',deps=['202_layer_v2_split_audit'],shard=i,shards=4)
    cpu_job('224_layer_v2_dev_shortlist','shortlist',teacher)
    publish_progress()


def eval_rows(root,run):
    folder=Path(root)/'evaluations'/run
    return [read(p) for p in sorted(folder.glob('*.json'))
            if p.name!='summary.json' and not p.name.endswith('.render.json')]


def expected_keys(manifest):return {(p['id'],s) for p in manifest['pairs'] for s in ['a','b']}


def complete_rows(root,run,manifest):
    rows=eval_rows(root,run)
    assert {(r['pair'],r['recipient']) for r in rows}==expected_keys(manifest),(root,run,'Missing/extra directions')
    assert len(rows)==len(expected_keys(manifest))
    return rows


def evaluate(root,run):
    root=Path(root)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH','/home/xzy/.cache/ms-playwright')
    cpu.ROOT=root
    cpu.evaluate(run)
    pairs={p['id']:p for p in read(root/'pairs/manifest.json')['pairs']}
    rows=eval_rows(root,run)
    for row in rows:
        pair=pairs[row['pair']]
        if row['render_state']=='rendered':
            stem=f"{row['pair']}_{row['recipient']}"
            image=root/'evaluations'/run/(stem+'.png')
            rendered=read(image.with_suffix('.render.json'))
            mask=np.asarray(Image.open(pair['changed_mask']).convert('L'))>0
            g=np.asarray(Image.open(image).convert('RGB').resize((800,500)),dtype=float)/255
            for side in ['a','b']:
                ref=np.asarray(Image.open(pair[side]['image']).convert('RGB'),dtype=float)/255
                row[side]['roi_rgb_similarity']=1-float(np.sqrt(np.mean((g[mask]-ref[mask])**2)))
                texts=read(Path(pair[side]['image']).with_suffix('.render.json'))['texts']
                score=0.
                for label in set(t['text'] for t in texts):
                    rr=np.array([t['bbox'] for t in texts if t['text']==label])
                    gg=np.array([t['bbox'] for t in rendered['texts'] if t['text']==label])
                    if not len(gg):continue
                    rc=(rr[:,:2]+rr[:,2:])/2;gc=(gg[:,:2]+gg[:,2:])/2
                    dist=np.mean(np.abs(rc[:,None,:]-gc[None,:,:]),axis=-1)
                    i,j=linear_sum_assignment(dist);score+=np.maximum(0.,1-dist[i,j]).sum()
                row[side]['text_position_similarity']=float(score/max(1,len(texts)))
        else:
            for side in ['a','b']:
                row[side].update(roi_rgb_similarity=0.,text_position_similarity=0.)
        atomic_json(root/'evaluations'/run/f"{row['pair']}_{row['recipient']}.json",row)
    atomic_json(root/'evaluations'/run/'summary.json',dict(run=run,n=len(rows),rows=rows,
        rendered=sum(r['render_state']=='rendered' for r in rows),truncated=sum(r['truncated'] for r in rows),
        roi_metric='RGB RMSE similarity in reference changed-pixel union; responds to color and alignment',
        text_position='Identical text strings matched by normalized center distance; missing reference text zero; renderer proxy'))
    publish_progress()


def effects(root,layers,manifest,metrics=METRICS):
    base={(r['pair'],r['recipient']):r for r in complete_rows(root,'baseline',manifest)}
    pairs={p['id']:p for p in manifest['pairs']};result={}
    for layer in layers:
        per_scene=defaultdict(list)
        for r in complete_rows(root,f'layer_{layer:02d}',manifest):
            b=base[(r['pair'],r['recipient'])];d,t=r['donor'],r['recipient']
            e={m:(r[d][m]-r[t][m])-(b[d][m]-b[t][m]) for m in metrics}
            gain={m:r[d][m]-b[d][m] for m in metrics}
            loss={m:b[t][m]-r[t][m] for m in metrics}
            per_scene[r['pair']].append(dict(effect=e,donor_gain=gain,recipient_loss=loss))
        grouped=defaultdict(list)
        for key,directions in per_scene.items():
            assert len(directions)==2
            pair=pairs[key]
            grouped[pair.get('template_family',pair['task'])].append(dict(
                pair=key,task=pair['task'],attribute=pair['attribute'],
                **{field:{m:float(np.mean([d[field][m] for d in directions])) for m in metrics}
                   for field in ['effect','donor_gain','recipient_loss']}))
        result[layer]=grouped
    return result


def group_values(grouped,metric,field='effect',attribute=None):
    out={}
    for key,scenes in grouped.items():
        chosen=[s for s in scenes if attribute is None or s['attribute']==attribute]
        if chosen:out[key]=float(np.mean([s[field][metric] for s in chosen]))
    return out


def cap_report():
    manifest=read(CAP/'manifest.json');metrics=METRICS[:6]+['clip']
    new=effects(CAP,[6,18,30],manifest,metrics)
    old=effects(OLD,[6,18,30],manifest,metrics)
    rows=[]
    for layer in [6,18,30]:
        row=dict(layer=layer)
        for label,value in [('old',old),('new',new)]:
            row[label]={m:float(np.mean(list(group_values(value[layer],m).values()))) for m in metrics}
        rows.append(row)
    availability=[]
    for run in ['baseline','layer_06','layer_18','layer_30']:
        rr=complete_rows(CAP,run,manifest)
        oo={(r['pair'],r['recipient']):r for r in complete_rows(OLD,run,manifest)}
        availability.append(dict(run=run,n=len(rr),rendered=sum(r['render_state']=='rendered' for r in rr),
            truncated=sum(r['truncated'] for r in rr),
            same_decoded_code=sum(r['code_sha256']==oo[(r['pair'],r['recipient'])]['code_sha256'] for r in rr)))
    data=dict(state='completed',uniform_cap=MAX_NEW,old_cap=2048,availability=availability,effects=rows,
        conclusion='Matched sensitivity check only; no independent layer-separation inference',
        any_truncated=any(a['truncated'] for a in availability))
    lookup={r['layer']:r for r in rows};matched={}
    for label in ['old','new']:
        a=lookup[18][label]['clip_fullcanvas']-lookup[6][label]['clip_fullcanvas']
        b=lookup[6][label]['text_f1']-lookup[18][label]['text_f1']
        matched[label]=dict(clip_L18_minus_L6=a,text_L6_minus_L18=b,
            both_expected_signs=a>1e-8 and b>1e-8)
    data['fixed_L18_L6_descriptive_check']=matched
    data['descriptive_sign_pattern_changed']=matched['old']['both_expected_signs']!=matched['new']['both_expected_signs']
    data['complete_generation_check_passed']=not data['any_truncated']
    atomic_json(CAP/'comparison.json',data)
    lines=['# 统一生成上限补算','',f'四臂均从2048统一提高至{MAX_NEW}，相同8组图、双向、64次生成；原结果保留。','',
           '| 层 | 旧全图CLIP效应 | 新全图CLIP效应 | 旧文本F1效应 | 新文本F1效应 |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['layer']} | {r['old']['clip_fullcanvas']:+.5f} | {r['new']['clip_fullcanvas']:+.5f} | {r['old']['text_f1']:+.5f} | {r['new']['text_f1']:+.5f} |")
    lines+=['',json.dumps(availability,ensure_ascii=False),'',
        '固定L18/L6的描述性符号检查：'+json.dumps(matched,ensure_ascii=False),'',
        '预期两方向是否同时成立的判定变化：'+str(data['descriptive_sign_pattern_changed'])+'。这是旧pilot匹配对照，不是独立显著性检验。','',
        '若仍有截断，只能报告敏感性结果，不能宣告完整生成验证通过。','']
    (CAP/'comparison.md').write_text('\n'.join(lines));publish_progress()


def shortlist():
    assert read(DATA/'preregistered_design.json')['scripts']==code_hashes(),'Preregistered implementation changed'
    manifest=read(DATA/'dev_manifest.json');files=list((DEV/'teacher').glob('*.json'))
    rows=[read(p) for p in files]
    assert {(r['pair'],r['recipient']) for r in rows}==expected_keys(manifest)
    assert len(rows)==len(expected_keys(manifest))
    per=defaultdict(lambda:defaultdict(list))
    for r in rows:
        assert len(r['layers'])==36
        per[r['attribute']][r['template_family']].append([v['donor_preference_change'] for v in r['layers']])
    curves={a:np.mean([np.mean(v,axis=0) for v in templates.values()],axis=0).tolist() for a,templates in per.items()}
    selected={a:int(np.argmax(np.asarray(v)[3:])+3) for a,v in curves.items()}
    layers=sorted({6,18,30,*selected.values()});assert len(layers)<=7
    evidence={p.name:sha(p) for p in sorted(files)}
    immutable(DATA/'candidate_shortlist.json',dict(state='completed',source_split='dev',
        dev_manifest_sha256=sha(DATA/'dev_manifest.json'),layers=layers,attribute_proposals=selected,
        teacher_curves=curves,evidence_sha256=evidence,
        caveat='Teacher-forcing shortlist only; final representatives selected by dev free-generation metrics'))
    evs=[]
    for layer in [-1,*layers]:
        run='baseline' if layer<0 else f'layer_{layer:02d}'
        name='230_layer_v2_dev_'+run
        gpu(name,DEV,DATA/'dev_manifest.json',layer,deps=['224_layer_v2_dev_shortlist'])
        ev='240_layer_v2_dev_eval_'+run;cpu_job(ev,'evaluate',[name],DEV,run);evs.append(ev)
    cpu_job('250_layer_v2_freeze_test','freeze',evs)
    publish_progress()


def freeze():
    assert read(DATA/'preregistered_design.json')['scripts']==code_hashes(),'Preregistered implementation changed'
    existing=DATA/'frozen_test_protocol.json'
    if existing.exists():
        frozen=read(existing)
        assert frozen['test_manifest_sha256']==sha(DATA/'test_manifest.json')
        assert frozen['dev_manifest_sha256']==sha(DATA/'dev_manifest.json')
        assert frozen['scripts']==code_hashes(),'Frozen code changed'
    else:
        assert not list((TEST/'generations').rglob('*.json')),'Test GPU outputs exist before freeze'
        manifest=read(DATA/'dev_manifest.json');short=read(DATA/'candidate_shortlist.json')
        assert short['dev_manifest_sha256']==sha(DATA/'dev_manifest.json')
        layers=short['layers'];rows=[r for run in ['baseline',*[f'layer_{l:02d}' for l in layers]] for r in complete_rows(DEV,run,manifest)]
        assert all(not r['truncated'] for r in rows),'Dev truncation: uniform generation-cap repair required before freeze'
        assert all(r['max_new_tokens']==MAX_NEW for r in rows)
        es=effects(DEV,layers,manifest)
        mapping={'clip':'clip_fullcanvas','text':'text_f1','color':'roi_rgb_similarity','position':'note_position'}
        representatives={}
        for name,metric in mapping.items():
            attr=name if name in ['color','position'] else None
            scores={l:float(np.mean(list(group_values(es[l],metric,attribute=attr).values()))) for l in layers}
            top=max(scores.values());representatives[name]=min(l for l in layers if scores[l]>=top-1e-8)
        scales={}
        for metric in METRICS:
            centered=[]
            for layer in layers:
                values=np.array(list(group_values(es[layer],metric).values()))
                centered.extend(values-values.mean())
            scale=float(np.sqrt(np.mean(np.square(centered))))
            scales[metric]=scale if scale>1e-8 else None
        frozen=dict(state='frozen',timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),
            dev_manifest_sha256=sha(DATA/'dev_manifest.json'),test_manifest_sha256=sha(DATA/'test_manifest.json'),
            preregistration_sha256=sha(DATA/'preregistered_design.json'),shortlist_sha256=sha(DATA/'candidate_shortlist.json'),
            test_layers=sorted({6,18,30,*representatives.values()}),representatives=representatives,
            primary_M=18,primary_D=representatives['text'],scales=scales,max_new_tokens=MAX_NEW,
            grouping='template clusters stratified by chart/web; directions averaged within scene',
            bootstrap_replicates=10000,seed=SEED,alpha=.05,minimum_standardized_simple_effect=.2,
            primary_tests=['clip(M)-clip(D)','text(D)-text(M)','standardized interaction'],
            correction='Holm across3primary tests;BH across secondary metric contrasts',
            scope=SCOPE,test_templates=read(DATA/'test_manifest.json')['templates'],scripts=code_hashes(),
            dev_metric_evidence_sha256={str(p.relative_to(DEV)):sha(p) for p in sorted((DEV/'evaluations').rglob('*.json')) if not p.name.endswith('.render.json')},
            limitation='No test scoring or outcome-based exclusions before freeze; synthetic8template-cluster test only')
        atomic_json(existing,frozen)
    immutable(TEST/'frozen_test_protocol.json',frozen)
    evs=[]
    for layer in [-1,*frozen['test_layers']]:
        run='baseline' if layer<0 else f'layer_{layer:02d}'
        gen='260_layer_v2_test_'+run
        gpu(gen,TEST,DATA/'test_manifest.json',layer,deps=['250_layer_v2_freeze_test'])
        ev='270_layer_v2_test_eval_'+run;cpu_job(ev,'evaluate',[gen],TEST,run);evs.append(ev)
    cpu_job('280_layer_v2_test_statistics','test-report',evs)
    publish_progress()


def code_hashes():
    return {n:sha(CODE/n) for n in ['layer_followup.py','layer_followup_gpu.py','layer_followup_data.py','layer_study.py','layer_study_cpu.py']}


def inference(values,tasks,seed=SEED):
    """Input rows are independent template clusters, never individual directions."""
    values=np.asarray(values,dtype=float)
    tasks=np.asarray(tasks);assert len(values)==len(tasks) and len(values)>1
    unique=sorted(set(tasks));observed=float(np.mean([values[tasks==t].mean() for t in unique]))
    weights=np.array([1/(len(unique)*np.sum(tasks==t)) for t in tasks])
    # Cluster sign randomization assumes symmetric paired differences under H0.
    if len(values)<=16:
        signs=np.array(list(itertools.product([-1,1],repeat=len(values))))
        null=(signs*values*weights).sum(axis=1)
        p=float(np.mean(null>=observed-1e-12))
    else:
        rng=np.random.default_rng(seed);signs=rng.choice([-1,1],size=(10000,len(values)))
        p=float((1+np.sum((signs*values*weights).sum(axis=1)>=observed-1e-12))/10001)
    rng=np.random.default_rng(seed);samples=[]
    for t in unique:
        v=values[tasks==t];samples.append(v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1))
    boots=np.mean(samples,axis=0)
    return dict(mean=observed,ci95=np.quantile(boots,[.025,.975]).tolist(),p_one_sided=p,
        template_clusters=len(values),by_task={t:float(values[tasks==t].mean()) for t in unique})


def adjust(ps,method='holm'):
    order=np.argsort(ps);out=np.ones(len(ps));n=len(ps)
    if method=='holm':
        prev=0.
        for i,j in enumerate(order):prev=max(prev,(n-i)*ps[j]);out[j]=min(1.,prev)
    else:
        prev=1.
        for i in reversed(range(n)):
            j=order[i];prev=min(prev,n*ps[j]/(i+1));out[j]=prev
    return out.tolist()


def test_report():
    frozen=read(DATA/'frozen_test_protocol.json');assert frozen['state']=='frozen'
    assert frozen['scripts']==code_hashes(),'Frozen code changed; do not reinterpret test under a new implementation'
    assert sha(DATA/'test_manifest.json')==frozen['test_manifest_sha256']
    assert sha(DATA/'dev_manifest.json')==frozen['dev_manifest_sha256']
    for relative,digest in frozen['dev_metric_evidence_sha256'].items():assert sha(DEV/relative)==digest
    manifest=read(DATA/'test_manifest.json');es=effects(TEST,frozen['test_layers'],manifest)
    M,D=frozen['primary_M'],frozen['primary_D'];keys=sorted(es[M]);tasks=[k.split('/')[0] for k in keys]
    cc={l:group_values(es[l],'clip_fullcanvas') for l in [M,D]}
    tt={l:group_values(es[l],'text_f1') for l in [M,D]}
    scale_c=frozen['scales']['clip_fullcanvas'];scale_t=frozen['scales']['text_f1']
    prim=[];identifiable=M!=D and scale_c is not None and scale_t is not None
    if identifiable:
        a=np.array([cc[M][k]-cc[D][k] for k in keys])/scale_c
        b=np.array([tt[D][k]-tt[M][k] for k in keys])/scale_t
        prim=[dict(name=n,**inference(v,tasks)) for n,v in [('clip_M_minus_D',a),('text_D_minus_M',b),('interaction',a+b)]]
        for r,p in zip(prim,adjust([r['p_one_sided'] for r in prim])):r['p_holm']=p
    secondary=[]
    for metric in METRICS:
        if metric in ['clip_fullcanvas','text_f1']:continue
        vM=group_values(es[M],metric);vD=group_values(es[D],metric)
        secondary.append(dict(metric=metric,contrast='M minus D',**inference([vM[k]-vD[k] for k in keys],tasks)))
    for r,p in zip(secondary,adjust([r['p_one_sided'] for r in secondary],'bh')):r['p_bh']=p
    rows=[r for run in ['baseline',*[f'layer_{l:02d}' for l in frozen['test_layers']]] for r in complete_rows(TEST,run,manifest)]
    truncated=sum(r['truncated'] for r in rows)
    gains=dict(clip_M=float(np.mean(list(group_values(es[M],'clip_fullcanvas','donor_gain').values()))),
               text_D=float(np.mean(list(group_values(es[D],'text_f1','donor_gain').values()))))
    passed=bool(identifiable and not truncated and all(r['p_holm']<.05 and r['ci95'][0]>0 for r in prim)
        and all(r['mean']>=.2 for r in prim[:2]) and all(v>0 for v in gains.values())
        and all(all(v>0 for v in r['by_task'].values()) for r in prim[:2]))
    result=dict(state='completed',scope=SCOPE,template_clusters=len(keys),test_scenes=len(manifest['pairs']),
        primary_identifiable=identifiable,primary_M=M,primary_D=D,primary=prim,secondary=secondary,
        donor_gains=gains,generated=len(rows),rendered=sum(r['render_state']=='rendered' for r in rows),
        truncated=truncated,double_dissociation_supported=passed,
        conclusion='Supports relative double dissociation within this controlled synthetic test' if passed else 'No confirmed double dissociation in this test',
        frozen_protocol_sha256=sha(DATA/'frozen_test_protocol.json'),
        limitations=['8 template clusters only; limited power',SCOPE,'Renderer text proxy, not OCR or human ground truth',
            'All failures retained; pixel color/position metrics are imperfect proxies'])
    result['metric_effects']={str(l):{m:dict(
        **inference(list(group_values(es[l],m).values()),[k.split('/')[0] for k in group_values(es[l],m)]),
        donor_gain=float(np.mean(list(group_values(es[l],m,'donor_gain').values()))),
        recipient_loss=float(np.mean(list(group_values(es[l],m,'recipient_loss').values()))))
        for m in METRICS} for l in frozen['test_layers']}
    atomic_json(DATA/'test_results.json',result)
    lines=['# 模板独立测试结果','',result['conclusion'],'',
        f"固定M=L{M}，dev选定D=L{D}；测试{result['test_scenes']}个场景、{len(keys)}个模板簇。",'',
        '| 预注册检验 | 标准化效应 | 95% CI | Holm p |','|---|---:|---|---:|']
    for r in prim:lines.append(f"| {r['name']} | {r['mean']:+.4f} | {r['ci95']} | {r['p_holm']:.4g} |")
    lines+=['','结论限于可控合成场景；没有替代原计划Janus/Vinci自然样本验证。','']
    (DATA/'test_results.md').write_text('\n'.join(lines));publish_progress()


def publish_progress():
    ROOT_REPORT=OLD.parents[1]/'reports/layer_followup_progress.md'
    disk=shutil.disk_usage(DATA).free/1024**3
    prereg=DATA/'preregistered_design.json';audit=DATA/'split_audit.json';frozen=DATA/'frozen_test_protocol.json'
    n={t:len(read(DATA/f'{t}_partial.json').get('pairs',[])) if (DATA/f'{t}_partial.json').exists() else 0 for t in ['chart','web']}
    lines=['# 层级分工：补算与独立测试进展','',time.strftime('%Y-%m-%d %H:%M:%S %z'),'',
        f'当前空闲{disk:.2f}GiB；新增GPU任务统一要求100GiB，低于门限保持排队。CPU参考资产预算128MiB、独立2GiB余量门。','',
        '- 补算：原8组配对、双向、基线/L6/L18/L30全部统一8192上限，64次生成，结果保存至独立目录。',
        '- 扩展：16种绘图/网页模板，192个参数场景，每场景只改一种属性。按整个模板划分dev96/test96，各8个模板簇，来源为可控合成。',
        '- 原计划400组Janus/Vinci自然配对仍是单独的待完成阶段；本线不能替代自然数据结论。',
        f"- CPU参考图准备进度：chart {n['chart']}/96，web {n['web']}/96。",'',
        '## 自动衔接顺序','',
        '1. CPU参考图渲染、目标属性检查、模板隔离/精确图像重复审计。',
        '2. 磁盘门满足后，匹配上限补算与dev全层扫描分卡运行，总上限6卡。',
        '3. dev扫描提供最多7个候选层，dev自由生成后按实际多指标选择代表层。',
        '4. 冻结dev/test哈希、代码、候选层、尺度、统计与上限；测试GPU作业仅在冻结成功后创建。',
        '5. 同一test输出评全图CLIP、TreeBLEU/代码BLEU、文字F1、文字位置、Note位置、ROI RGB/颜色直方图。',
        '6. 对方向先按场景平均，再按模板聚合；分任务模板簇bootstrap10000次及簇符号检验，3个主检验Holm校正，次要检验BH校正。','',
        '## 结论状态','',
        '本页按已落盘的分阶段结果更新，不预设双重分离成功。D若等于L18、任一方向不成立、区间跨0、效应过小或仍截断，均不能确认分离。','']
    for path,title in [(prereg,'预注册规则'),(audit,'分组与重复审计'),(frozen,'已冻结测试方案'),(CAP/'comparison.md','统一上限对照'),(DATA/'test_results.md','独立测试结果')]:
        if path.exists():lines+=['['+title+']('+str(path)+')','']
    if frozen.exists():lines+=['冻结层：'+str(read(frozen)['test_layers']),'']
    if (DATA/'test_results.json').exists():lines+=['测试结论：'+read(DATA/'test_results.json')['conclusion'],'']
    if (DATA/'template_overview.png').exists():lines+=['![按模板划分的独立场景]('+str(DATA/'template_overview.png')+')','']
    ROOT_REPORT.write_text('\n'.join(lines))
    atomic_json(DATA/'progress.json',dict(timestamp=time.time(),disk_free_gib=disk,gpu_gate_gib=100,
        gpu_gate_satisfied=disk>=100,reference_pairs=n,split_audit=audit.exists(),test_protocol_frozen=frozen.exists(),
        cap_results=(CAP/'comparison.json').exists(),test_results=(DATA/'test_results.json').exists(),scope=SCOPE))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',required=True,
        choices=['setup','evaluate','cap-report','shortlist','freeze','test-report','progress'])
    ap.add_argument('--root',type=Path);ap.add_argument('--run');a=ap.parse_args()
    DATA.mkdir(parents=True,exist_ok=True)
    if a.mode=='evaluate':evaluate(a.root,a.run)
    else:{'setup':setup,'cap-report':cap_report,'shortlist':shortlist,'freeze':freeze,
          'test-report':test_report,'progress':publish_progress}[a.mode]()


if __name__=='__main__':main()

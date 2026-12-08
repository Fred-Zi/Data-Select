"""CPU evaluation, dev-only freezing and grouped test reporting."""
import argparse
from collections import defaultdict, Counter
import itertools
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from vfl_size_common_20261113b import *


def smooth(a):return np.convolve(a,np.ones(3)/3,mode='same')
def peak(a):return int(np.argmax(smooth(a)[3:])+3)


def freeze():
    guard();pairs=read(ROOT/'dev_manifest.json')['pairs']
    rows=[read(p) for p in (ROOT/'dev/scan').glob('*.json')]
    assert len(rows)==len(pairs)*2
    assert {(r['pair'],r['recipient']) for r in rows}=={(p['id'],s) for p in pairs for s in ['a','b']}
    selected={};by_size={};curves={};layers={}
    for task in FAMILIES:
        selected[task]={};by_size[task]={};curves[task]={}
        for attr in ATTRS+['all']:
            rr=[r for r in rows if r['task']==task and (attr=='all' or r['attribute']==attr)]
            curve=np.mean([r['curves']['flip_rate'] for r in rr],axis=0)
            selected[task][attr]=peak(curve);curves[task][attr]=curve.tolist()
            by_size[task][attr]={size:peak(np.mean([r['curves']['flip_rate'] for r in rr if r['size']==size],axis=0)) for size in SIZES}
        layers[task]=sorted({-1,6,18,30,*selected[task].values()})
    atomic_json(ROOT/'dev_frozen.json',dict(state='frozen',protocol_sha256=sha(ROOT/'protocol.json'),
        source_split='dev',selected=selected,size_peaks=by_size,generation_layers=layers,
        curves=curves,scope='VFL sensitivity candidate layers; not macro metric optima'))
    plot_scan('dev')


def plot_scan(split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[read(p) for p in (ROOT/split/'scan').glob('*.json')]
    if not rows:return
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for i,task in enumerate(FAMILIES):
        for j,attr in enumerate(ATTRS):
            ax=axes[i,j]
            for size in SIZES:
                rr=[r for r in rows if r['task']==task and r['attribute']==attr and r['size']==size]
                if rr:ax.plot(range(36),smooth(np.mean([r['curves']['flip_rate'] for r in rr],axis=0)),label=size)
            ax.axvspan(-.5,2.5,color='gray',alpha=.15)
            ax.set(title=f'{task} / {attr}',xlabel='Decoder layer (0-based)',ylabel='Original local flip rate')
            if i==0 and j==0:ax.legend()
    fig.suptitle(f'{split}: measured-area matched VFL; sensitivity is not functional accuracy')
    fig.tight_layout();fig.savefig(ROOT/f'{split}_area_curves.png',dpi=160);plt.close(fig)


METRICS=['clip_fullcanvas','treebleu','code_bleu','text_char_score','text_exact_f1','numeric_f1',
         'text_bbox_iou','roi_color_score','roi_pixel_score','context_pixel_score']


def evaluate(split,shard):
    from layer_study_cpu import strip,subprocess_render,RenderInfrastructureError,load_clip_embedding,metrics
    from vfl_fine_metrics import text_scores,color_scores
    guard();pairs={p['id']:p for p in read(ROOT/f'{split}_manifest.json')['pairs']}
    embed=load_clip_embedding()
    paths=sorted((ROOT/split/'generations').glob('*/*.json'))[shard::SHARDS]
    for path in paths:
        budget();result=read(path);pair=pairs[result['pair']];dest=ROOT/split/'evaluations'/path.parent.name/path.name
        if dest.exists():assert read(dest)['protocol_sha256']==sha(ROOT/'protocol.json');continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        code=dest.with_suffix('.py' if pair['task']=='chart' else '.html');code.write_text(strip(result['text'],pair['task']))
        png=dest.with_suffix('.png');row={k:v for k,v in result.items() if k!='text'}
        row.update(generated_code=str(code),generated_png=str(png))
        try:
            rendered=subprocess_render(code,pair['task'],png)
            row['render_state']='rendered'
        except RenderInfrastructureError:raise
        except Exception as exc:
            row.update(render_state='failed',render_error=repr(exc))
        valid=row['render_state']=='rendered' and not row['truncated']
        row['complete_valid_output']=valid
        for side in ['a','b']:
            if not valid:
                row[side]={m:0. for m in METRICS};continue
            m=metrics(pair,code,png,rendered,pair[side],embed)
            ref=read(Path(pair[side]['image']).with_suffix('.render.json'))
            m.update(text_scores(ref['texts'],rendered['texts']))
            a=np.asarray(Image.open(pair[side]['image']).convert('RGB'))
            image=Image.open(png).convert('RGB');row['generated_canvas']=list(image.size)
            b=np.asarray(image.resize((800,500)))
            mask=np.asarray(Image.open(pair['changed_mask']))>0
            delta=np.abs(a.astype(float)-b)/255
            m['roi_pixel_score']=float(1-delta[mask].mean())
            m['context_pixel_score']=float(1-delta[~mask].mean())
            if pair['attribute']!='text':m.update(color_scores(a,b,mask))
            else:
                from skimage.color import rgb2lab,deltaE_ciede2000
                pts=np.flatnonzero(mask.ravel());pts=pts[np.linspace(0,len(pts)-1,min(4096,len(pts)),dtype=int)]
                ar=a.reshape(-1,3)[pts]/255;br=b.reshape(-1,3)[pts]/255
                de=float(deltaE_ciede2000(rgb2lab(ar[None])[0],rgb2lab(br[None])[0]).mean())
                m.update(roi_deltaE00=de,roi_color_score=float(np.exp(-de/20)))
            row[side]=m
        atomic_json(dest,row)
        atomic_json(ROOT/f'progress/evaluate_{split}_{shard}.json',dict(last=path.stem,layer=row['layer'],timestamp=time.time()))
        print('evaluated',split,path.parent.name,path.stem,row['complete_valid_output'],flush=True)


def evaluation_rows(split):
    return [read(p) for p in (ROOT/split/'evaluations').glob('*/*.json') if not p.name.endswith('.render.json')]


def directional_effects(split):
    rows=evaluation_rows(split);base={(r['pair'],r['recipient']):r for r in rows if r['layer']==-1}
    effects=[]
    for r in rows:
        if r['layer']==-1:continue
        b=base[(r['pair'],r['recipient'])];d,t=r['donor'],r['recipient']
        effects.append(dict(task=r['task'],attribute=r['attribute'],size=r['size'],layer=r['layer'],
            pair=r['pair'],recipient=t,cluster=r['template_family'],change_fraction=r['change_fraction'],
            **{m:(r[d][m]-r[t][m])-(b[d][m]-b[t][m]) for m in METRICS}))
    return effects


def freeze_metrics():
    rows=evaluation_rows('dev');pairs=read(ROOT/'dev_manifest.json')['pairs'];frozen=read(ROOT/'dev_frozen.json')
    expected={(p['id'],s,l) for p in pairs for s in ['a','b'] for l in frozen['generation_layers'][p['task']]}
    assert {(r['pair'],r['recipient'],r['layer']) for r in rows}==expected
    effects=directional_effects('dev');chosen={};scales={}
    for task in FAMILIES:
        chosen[task]={};scales[task]={}
        for metric,attr in [('clip_fullcanvas','structure'),('treebleu','structure'),('text_char_score','text'),('roi_color_score','color')]:
            rr=[r for r in effects if r['task']==task and (attr is None or r['attribute']==attr)]
            means={l:float(np.mean([r[metric] for r in rr if r['layer']==l])) for l in frozen['generation_layers'][task] if l>=0}
            chosen[task][metric]=min(means,key=lambda l:(-means[l],l))
            # Frozen dev dispersion, no test normalization or test peak selection.
            scales[task][metric]=max(float(np.std([r[metric] for r in rr])),1e-6)
    atomic_json(ROOT/'metric_frozen.json',dict(state='frozen',protocol_sha256=sha(ROOT/'protocol.json'),
        source_split='dev',metric_layers=chosen,metric_scales=scales,test_generation_layers=frozen['generation_layers'],
        tests=guard()['statistics'],scope='conditional on finite dev candidate layers, not an exhaustive36-layer free-generation optimum'))


def grouped_test(values):
    values=np.asarray(values,float);n=len(values)
    if n==0:return dict(n_clusters=0,mean=None,ci95=None,p=None)
    rng=np.random.default_rng(42)
    means=values[rng.integers(0,n,(4000,n))].mean(1)
    observed=float(values.mean())
    signs=np.asarray(list(itertools.product([-1,1],repeat=n))) if n<=16 else rng.choice([-1,1],(65536,n))
    p=float(np.mean((signs*values).mean(1)>=observed-1e-12))
    return dict(n_clusters=n,mean=observed,ci95=np.quantile(means,[.025,.975]).tolist(),p=p)


def holm(rows):
    ordered=sorted([r for r in rows if r['p'] is not None],key=lambda r:r['p']);last=0.
    for i,r in enumerate(ordered):last=max(last,min(1.,(len(ordered)-i)*r['p']));r['holm_p']=last


def report(split):
    guard();plot_scan(split);effects=directional_effects(split);aggregates=[]
    for task,attr,size,layer in sorted({(r['task'],r['attribute'],r['size'],r['layer']) for r in effects}):
        rr=[r for r in effects if (r['task'],r['attribute'],r['size'],r['layer'])==(task,attr,size,layer)]
        aggregates.append(dict(task=task,attribute=attr,size=size,layer=layer,n=len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in METRICS}))
    tests=[];domain_tests=[];pooled=defaultdict(dict);stability=[]
    if (ROOT/'dev_frozen.json').exists():
        frozen=read(ROOT/'dev_frozen.json')
        scans=[read(p) for p in (ROOT/split/'scan').glob('*.json')]
        for task in FAMILIES:
            for attr in ATTRS:
                common=frozen['selected'][task][attr]
                for size in SIZES:
                    rr=[r for r in scans if r['task']==task and r['attribute']==attr and r['size']==size]
                    if not rr:continue
                    clusters=defaultdict(list)
                    for r in rr:clusters[r['template_family']].append(r['curves']['flip_rate'])
                    array=np.asarray([np.mean(v,axis=0) for v in clusters.values()]);curve=smooth(array.mean(0))
                    denom=max(float(curve[3:].max()),1e-12)
                    rng=np.random.default_rng(42);ratios=[]
                    for indices in rng.integers(0,len(array),(1000,len(array))):
                        c=smooth(array[indices].mean(0));ratios.append(float(c[common]/max(c[3:].max(),1e-12)))
                    stability.append(dict(task=task,attribute=attr,size=size,dev_shared_layer=common,
                        descriptive_peak=peak(array.mean(0)),shared_layer_response_fraction=float(curve[common]/denom),
                        response_fraction_ci95=np.quantile(ratios,[.025,.975]).tolist(),n_template_clusters=len(array)))
    if split=='test':
        f=read(ROOT/'metric_frozen.json')
        for task in FAMILIES:
            for macro,detail,macro_attr in [('clip_fullcanvas','text_char_score','structure'),('treebleu','text_char_score','structure'),('roi_color_score','text_char_score','color')]:
                m=f['metric_layers'][task][macro];d=f['metric_layers'][task][detail]
                for size in SIZES:
                    rr=[r for r in effects if r['task']==task and r['size']==size]
                    index={(r['cluster'],r['attribute'],r['recipient'],r['layer']):r for r in rr}
                    cluster=defaultdict(lambda:defaultdict(list))
                    for key,side in sorted({(r['cluster'],r['recipient']) for r in rr}):
                        a=index[key,macro_attr,side,m];b=index[key,macro_attr,side,d]
                        c=index[key,'text',side,m];e=index[key,'text',side,d]
                        u=(a[macro]-b[macro])/f['metric_scales'][task][macro]
                        v=(e[detail]-c[detail])/f['metric_scales'][task][detail]
                        cluster[key]['macro'].append(u);cluster[key]['detail'].append(v)
                        cluster[key]['interaction'].append(u+v)
                    for contrast in ['macro','detail','interaction']:
                        vals=[float(np.mean(v[contrast])) for v in cluster.values()]
                        domain_tests.append(dict(task=task,size=size,macro=macro,detail=detail,contrast=contrast,
                            macro_layer=m,detail_layer=d,**grouped_test(vals)))
                        for key,v in cluster.items():pooled[size,macro,detail,contrast][key]=float(np.mean(v[contrast]))
        for (size,macro,detail,contrast),values in pooled.items():
            tests.append(dict(task='pooled_domains',size=size,macro=macro,detail=detail,contrast=contrast,
                **grouped_test(list(values.values()))))
        holm(tests)
    rows=evaluation_rows(split);judge=read(ROOT/'judge_calibration.json') if (ROOT/'judge_calibration.json').exists() else {}
    judge_rows=[read(p) for p in (ROOT/split/'judge').glob('*/*.json')]
    objective={(r['pair'],r['recipient'],r['layer']):r for r in rows}
    judge_values={}
    for r in judge_rows:
        key=(r['pair'],r['recipient'],r['layer']);valid=objective[key]['complete_valid_output']
        judge_values[key]={s:float(valid and r[s].get('property_equivalent') is True) for s in ['a','b']}
    judge_effects=[]
    if judge.get('state')=='passed':
        for key,values in judge_values.items():
            pair,side,layer=key
            if layer<0:continue
            base=judge_values[(pair,side,-1)];other='b' if side=='a' else 'a'
            judge_effects.append(dict(pair=pair,recipient=side,layer=layer,
                property_directional_gain=(values[other]-values[side])-(base[other]-base[side])))
    info=dict(state='completed',split=split,generated_outputs=len(rows),rendered=sum(r['render_state']=='rendered' for r in rows),
        truncated=sum(r['truncated'] for r in rows),complete_valid=sum(r['complete_valid_output'] for r in rows),
        aggregates=aggregates,confirmatory_tests=tests,exploratory_domain_tests=domain_tests,
        size_stability=stability,judge_calibration=judge.get('state','pending'),
        model_judge_directional_effects=judge_effects,model_judge_scored_outputs=len(judge_rows),
        conclusion='Report fixed-dev-layer effects and uncertainty; no preset layer-separation conclusion',
        protocol_sha256=sha(ROOT/'protocol.json'))
    if split=='pilot':
        groups={task:[r for r in rows if r['task']==task] for task in FAMILIES}
        domain_rates={task:sum(r['complete_valid_output'] for r in rr)/max(1,len(rr)) for task,rr in groups.items()}
        passed=(len(rows)==192 and all(len(rr)==96 for rr in groups.values())
                and info['complete_valid']/max(1,len(rows))>=.75 and all(v>=.75 for v in domain_rates.values()))
        info.update(state='passed' if passed else 'failed_generation_gate',
                    gate_passed=passed,domain_complete_valid_rates=domain_rates)
    atomic_json(ROOT/f'{split}_results.json',info)
    if split=='pilot':
        assert info['gate_passed'], ('pilot complete/render validity below75% or incomplete; all outputs preserved',info['complete_valid'],info['domain_complete_valid_rates'])
    lines=[f'# VFL升级版：{split}结果','',f"生成输出：{len(rows)}；完整且可渲染：{info['complete_valid']}；截断：{info['truncated']}。",'',
        '面积采用实际RGB变化像素比例，三档分别约0.2%、0.8%、3.2%，逐样本校准至目标±4%。原图、差异mask、448px输入变化面积、RGB强度均留存。',
        '局部flip只定位敏感性；功能结论使用完整生成、相同输出指标与冻结dev层的test交互检验。TreeBLEU并非纯宏观视觉指标。',
        f"本地模型裁判校准：{info['judge_calibration']}；同模型未干预评分仅作辅助，不构成独立语义证明。",'',
        f'![分尺寸全层曲线]({ROOT}/{split}_area_curves.png)','',
        '详细结果、各属性/尺寸效应及校正检验见同目录JSON。人工标注按此前指示跳过；本轮为合成模板验证。']
    (ROOT/f'{split}_results.md').write_text('\n'.join(lines)+'\n')
    if aggregates:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,4,figsize=(16,7))
        for i,task in enumerate(FAMILIES):
            for j,(metric,attr) in enumerate([('clip_fullcanvas','structure'),('treebleu','structure'),('text_char_score','text'),('roi_color_score','color')]):
                ax=axes[i,j]
                for size in SIZES:
                    rr=sorted([r for r in aggregates if r['task']==task and r['attribute']==attr and r['size']==size],key=lambda r:r['layer'])
                    if rr:ax.plot([r['layer'] for r in rr],[r[metric] for r in rr],marker='o',label=size)
                ax.axhline(0,color='gray',linewidth=.5);ax.set(title=f'{task}: {metric}',xlabel='Actual generated layer arms',ylabel='Donor preference gain vs baseline')
                if i==0 and j==0:ax.legend()
        fig.suptitle(f'{split}: complete generation metrics; sparse arms, no interpolation inference')
        fig.tight_layout();fig.savefig(ROOT/f'{split}_generation_curves.png',dpi=160);plt.close(fig)


def launch():
    freeze_protocol();assets='890_vfl_size_r3_assets_20261113'
    controls=submit('900_vfl_size_r3_controls','gpu','vfl_size_gpu_20261113b.py',['--mode','controls'],['891_vfl_size_r3_pilot_assets'])
    pilot=[]
    for i in range(SHARDS):
        pilot.append(submit(f'901_vfl_size_r3_pilot_generate{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','generate','--split','pilot','--shard',str(i)],[controls]))
    ev=[]
    for i in range(SHARDS):ev.append(submit(f'902_vfl_size_r3_pilot_evaluate{i}','cpu','vfl_size_cpu_20261113b.py',['--mode','evaluate','--split','pilot','--shard',str(i)],pilot))
    pilot_report=submit('903_vfl_size_r3_pilot_report','cpu','vfl_size_cpu_20261113b.py',['--mode','report','--split','pilot'],ev)
    judge_calibration=submit('904_vfl_size_r3_judge_calibration','gpu','vfl_size_gpu_20261113b.py',['--mode','calibrate_judge'],[controls])
    dev=[]
    for i in range(SHARDS):dev.append(submit(f'910_vfl_size_r3_dev_scan{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','scan','--split','dev','--shard',str(i)],[controls,assets,pilot_report]))
    freeze_job=submit('920_vfl_size_r3_freeze_layers','cpu','vfl_size_cpu_20261113b.py',['--mode','freeze'],dev)
    dg=[]
    for i in range(SHARDS):dg.append(submit(f'930_vfl_size_r3_dev_generate{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','generate','--split','dev','--shard',str(i)],[freeze_job,pilot_report]))
    de=[]
    for i in range(SHARDS):de.append(submit(f'940_vfl_size_r3_dev_evaluate{i}','cpu','vfl_size_cpu_20261113b.py',['--mode','evaluate','--split','dev','--shard',str(i)],dg))
    frozen_metrics=submit('950_vfl_size_r3_freeze_metrics','cpu','vfl_size_cpu_20261113b.py',['--mode','freeze_metrics'],de)
    tg=[];ts=[]
    for i in range(SHARDS):
        ts.append(submit(f'960_vfl_size_r3_test_scan{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','scan','--split','test','--shard',str(i)],[frozen_metrics]))
        tg.append(submit(f'961_vfl_size_r3_test_generate{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','generate','--split','test','--shard',str(i)],[frozen_metrics]))
    te=[];tj=[]
    for i in range(SHARDS):
        te.append(submit(f'970_vfl_size_r3_test_evaluate{i}','cpu','vfl_size_cpu_20261113b.py',['--mode','evaluate','--split','test','--shard',str(i)],tg))
        tj.append(submit(f'971_vfl_size_r3_test_judge{i}','gpu','vfl_size_gpu_20261113b.py',['--mode','judge','--split','test','--shard',str(i)],tg+[judge_calibration]))
    submit('980_vfl_size_r3_final_report','cpu','vfl_size_cpu_20261113b.py',['--mode','report','--split','test'],te+tj+ts)
    atomic_json(ROOT/'launch.json',dict(state='queued',timestamp=time.time(),assets_separate_cpu_service=True,
        cpu_separate_from_gpu=True,max_project_gpus=6,disk_reserve_gib=20))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['launch','freeze','evaluate','freeze_metrics','report'],required=True)
    parser.add_argument('--split',default='pilot',choices=['pilot','dev','test']);parser.add_argument('--shard',default=0,type=int)
    args=parser.parse_args()
    if args.mode=='evaluate':evaluate(args.split,args.shard)
    elif args.mode=='report':report(args.split)
    else:globals()[args.mode]()

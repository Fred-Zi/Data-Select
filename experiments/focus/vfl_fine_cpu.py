"""Separate CPU preparation, existing-output scoring, and fine VFL inference."""
import argparse
from collections import defaultdict, Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from layer_followup_data import FAMILIES, ATTRS, split_of, chart_source, web_source
from layer_study_cpu import subprocess_render, valid_render
from runtime import atomic_json, disk_reserve_gib
from vfl_fine_metrics import text_scores, color_scores, validate

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_fine_20261103')
OLD = ROOT.parent/'vfl_repeat_20261101'
GENERATED = ROOT.parent/'template_disjoint_v3/test'
CODE = Path(__file__).resolve().parent
QUEUE = ROOT.parents[1]/'runs/queue'
PY = '/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
SEED = 20261103
PRIMARY = ['local_directional_gain', 'final_directional_gain',
           'local_donor_token_accuracy_gain', 'final_donor_token_accuracy_gain']


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def immutable(p, value):
    if Path(p).exists(): assert read(p) == value, f'Frozen artifact changed: {p}'
    else: atomic_json(p, value)


def gate():
    if shutil.disk_usage(ROOT).free < disk_reserve_gib()*1024**3:
        raise RuntimeError('Fine study20GiB central disk reserve')


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    scripts = ['vfl_fine_cpu.py', 'vfl_fine_gpu.py', 'vfl_fine_metrics.py',
               'vfl_repeat_gpu.py', 'layer_followup_data.py', 'layer_study_cpu.py']
    protocol = dict(state='registered_before_fine_GPU_or_existing_metric_results', seed=SEED,
        request='Refine the auxiliary L25 color and L8 web text signals; do not assume functional specialization',
        scope='controlled synthetic attribute probes and retrospective generated-output metrics; not natural Janus/Vinci',
        layers=list(range(36)), indexing='zero based, same as original VFL',
        patch='Original VFL donor image vision states at decoder boundary; read local output and final output separately',
        readout='causal shift cs-1:ce-1; shared token prefix then full competing attribute continuation',
        likelihood='sum logprob full candidate suffix, with length-mean sensitivity; two branches use identical pre-attribute context',
        directional_gain='(patched donor-candidate logprob minus recipient-candidate logprob) minus same-layer clean-recipient logodds',
        correctness='token accuracy and all-token correctness under candidate teacher forcing; NOT free generation exact-match',
        dev='Reuse96 old development pairs, never previous test outcomes to choose refined peaks',
        fresh_test=dict(scenes=list(range(24,36)), pairs=96, heldout_templates=True,
            new_text_pairs=[['CEDAR','MAPLE'],['NORTH','SOUTH'],['RAVEN','FINCH']],
            new_color_pairs=[['#166534','#b91c1c'],['#7c3aed','#ea580c'],['#0891b2','#a21caf']],
            position='chart0.22/0.62, web176/496px',
            caveat='New templates/scenes AND attribute values; failure may reflect any of those changes'),
        selection='dev3-point smoothed local_directional_gain max over3..34; lowest-index exact tie; freeze before test GPU',
        inference='two directions averaged within scene, then scenes within template; equal templates',
        contrasts=['color L25 minus L8 pooled across both tasks', 'web text L8 minus L25',
                   'web interaction: (color L25-L8) + (text L8-L25)'],
        statistics='raw directional_gain at fixed layers; template-cluster bootstrap10000 CI and exact one-sided sign flip; Holm3',
        caution='Only4 template clusters per task: minimum nonzero exact one-sided p=.0625; no promise of significance',
        existing_outputs='Retrospective same1152 v3 outputs at baseline,L6,L8,L9,L18,L30; no L25 generations exist here',
        fine_metrics=['renderer text CER, exact-string F1, numeric F1', 'exact-text bbox IoU and center fidelity',
                      'fixed reference changed-pixel ROI CIEDE2000 and separate location-independent chromatic palette coverage'],
        denominator='All1152 outputs retained; failed render similarity0, raw error null with explicit failure; no white-image surrogate',
        exclusions='No human annotation claimed, no OCR claimed, no macro/fine double-dissociation conclusion from auxiliary probes',
        resources=dict(max_gpus=6, disk_reserve_gib=20, cpu_gpu_separate=True),
        inherited_dev_sha256=sha(OLD/'dev_manifest.json'),
        previous_generation_manifest_sha256=sha(GENERATED/'pairs/manifest.json'),
        scripts={n:sha(CODE/n) for n in scripts})
    immutable(ROOT/'protocol.json', protocol)
    jobs = []
    def submit(name, kind, mode, deps=(), extra=()):
        argv = [PY, '-u', str(CODE/('vfl_fine_gpu.py' if kind == 'gpu' else 'vfl_fine_cpu.py'))]
        argv += list(extra) if kind == 'gpu' else ['--mode', mode]
        spec = dict(kind=kind, argv=argv, depends_on=list(deps), min_free_gib=20,
                    monitor_stall_seconds=7200)
        if kind == 'gpu': spec['gpus'] = 1
        immutable(QUEUE/(name+'.json'), spec); jobs.append(name)
    submit('510_fine_prepare', 'cpu', 'prepare')
    submit('511_fine_existing_outputs', 'cpu', 'existing')
    dev = []
    for shard in range(2):
        name=f'520_fine_dev_{shard}'; dev.append(name)
        submit(name, 'gpu', None, ['510_fine_prepare'], ['--split','dev','--shard',str(shard)])
    submit('530_fine_freeze', 'cpu', 'freeze', dev)
    test = []
    for shard in range(2):
        name=f'540_fine_test_{shard}'; test.append(name)
        submit(name, 'gpu', None, ['530_fine_freeze'], ['--split','test','--shard',str(shard)])
    submit('550_fine_report', 'cpu', 'report', test+['511_fine_existing_outputs'])
    (ROOT/'README.md').write_text('''# VFL 细化指标验证

原有 L25 颜色、L8 网页文字仅为“属性预测翻转率”候选层，本轮检验是否朝正确属性改变。

- GPU：原 VFL 边界替换，36 层，局部读出与最终读出分开；比较完整正确/原始属性候选的条件概率，因果位置已对齐。
- CPU：复用既有 1152 个生成输出，同时保留 CLIP/TreeBLEU，补文字 CER、文本/数字匹配、文字框 IoU/中心、局部 ΔE00 与色板覆盖。
- 开发集 96 对，冻结后才进入全新测试集 96 对；测试更换场景、模板、文字和配色。
- 文字取自渲染器，并非 OCR 或独立人工真值。已有生成输出没有 L25，因此不能用它们宣布 L25 生成颜色最佳。
- 低层0–2的 DeepStack 混杂保留并标注，不参与候选层选择；层号均从0开始。
- 结果文件：existing_metrics.md 为回溯补算，dev_frozen.json 为新指标候选，results.md 为新独立测试。

任务由统一队列调度；最多6张空闲GPU，保留20GiB磁盘，CPU/GPU任务分开。当前结果以实际文件与队列状态为准。
''')
    print(json.dumps(dict(state='queued', jobs=jobs)), flush=True)


def prepare():
    gate(); os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH','/home/xzy/.cache/ms-playwright')
    atomic_json(ROOT/'metric_validation.json', validate())
    immutable(ROOT/'dev_manifest.json', read(OLD/'dev_manifest.json'))
    pairs=[]
    for task, families in FAMILIES.items():
        for family in families:
            if split_of(task, family) != 'test': continue
            for scene in range(24,36):
                gate(); attr=ATTRS[scene%4]
                pair=dict(id=f'{task}_{family}_{scene:02d}_{attr}', task=task, attribute=attr,
                    template_family=task+'/'+family, scene_family=f'{task}/{family}/{scene}', split='test')
                folder=ROOT/'test_pairs'/pair['id']; folder.mkdir(parents=True,exist_ok=True)
                for side in ['a','b']:
                    code, loc=(chart_source if task=='chart' else web_source)(family,scene,attr,side)
                    # Same-length replacements preserve exact attribute offsets.
                    index=(scene-24)//4
                    if attr=='text':
                        names=[['CEDAR','MAPLE'],['NORTH','SOUTH'],['RAVEN','FINCH']][index]
                        code=code.replace('ALPHA' if side=='a' else 'OMEGA', names[side=='b'])
                    elif attr=='color':
                        colors=[['#166534','#b91c1c'],['#7c3aed','#ea580c'],['#0891b2','#a21caf']][index]
                        code=code.replace('#2678b8' if side=='a' else '#c74838',colors[side=='b'])
                    elif attr=='position':
                        old=(['0.12','0.72'] if task=='chart' else ['96','576'])[side=='b']
                        new=(['0.22','0.62'] if task=='chart' else ['176','496'])[side=='b']
                        lo,hi=loc; code=code[:lo]+code[lo:hi].replace(old,new)+code[hi:]
                        loc=[lo, hi+len(new)-len(old)]
                    src=folder/(side+('.py' if task=='chart' else '.html'))
                    if src.exists(): assert src.read_text()==code
                    else: src.write_text(code)
                    image=folder/(side+'.png')
                    if not valid_render(image): subprocess_render(src,task,image)
                    pair[side]=dict(code=str(src), image=str(image), attribute_span=loc,
                                    code_sha256=sha(src), image_sha256=sha(image))
                ca,cb=[Path(pair[s]['code']).read_text() for s in ['a','b']]
                sa,sb=[pair[s]['attribute_span'] for s in ['a','b']]
                assert ca[:sa[0]]==cb[:sb[0]] and ca[sa[1]:]==cb[sb[1]:]
                aa,bb=[np.asarray(Image.open(pair[s]['image']).convert('RGB')) for s in ['a','b']]
                assert np.any(aa!=bb)
                pairs.append(pair); print('prepared',pair['id'],flush=True)
    assert len(pairs)==96
    dev=read(ROOT/'dev_manifest.json')['pairs']
    assert {p['template_family'] for p in dev}.isdisjoint({p['template_family'] for p in pairs})
    seen={p[s]['image_sha256'] for split in ['dev','test'] for p in read(OLD/(split+'_manifest.json'))['pairs'] for s in ['a','b']}
    seen|={p[s]['image_sha256'] for p in read(GENERATED/'pairs/manifest.json')['pairs'] for s in ['a','b']}
    assert seen.isdisjoint({p[s]['image_sha256'] for p in pairs for s in ['a','b']})
    immutable(ROOT/'test_manifest.json',dict(state='completed',split='test',pairs=pairs))
    atomic_json(ROOT/'asset_validation.json',dict(state='passed',dev_pairs=96,test_pairs=96,
        previous_exact_image_overlap=0, dev_test_template_overlap=0, every_pair_visible_change=True))


def existing():
    gate(); atomic_json(ROOT/'metric_validation.json',validate())
    pairs={p['id']:p for p in read(GENERATED/'pairs/manifest.json')['pairs']}
    refs={}; masks={}; rows=[]
    for run in ['baseline','layer_06','layer_08','layer_09','layer_18','layer_30']:
        files=sorted((GENERATED/'evaluations'/run).glob('*.json'))
        files=[p for p in files if not p.name.endswith('.render.json') and p.name!='summary.json']
        assert len(files)==192
        for path in files:
            gate(); original=read(path); pair=pairs[original['pair']]
            dest=ROOT/'existing'/run/path.name
            if dest.exists(): rows.append(read(dest)); continue
            row={k:original[k] for k in ['pair','task','attribute','recipient','donor','render_state','truncated','template_family']}
            row['run']=run; row['source']=str(path)
            for side in ['a','b']:
                metrics=dict(original[side])
                if original['render_state']=='rendered':
                    key=(pair['id'],side)
                    if key not in refs:
                        refs[key]=(read(Path(pair[side]['image']).with_suffix('.render.json'))['texts'],
                                   np.asarray(Image.open(pair[side]['image']).convert('RGB')))
                    texts,ref=refs[key]
                    generated=read(path.with_suffix('.render.json'))['texts']
                    metrics.update(text_scores(texts,generated))
                    if pair['attribute']=='color':
                        if pair['id'] not in masks:
                            aa,bb=[np.asarray(Image.open(pair[s]['image']).convert('RGB')) for s in ['a','b']]
                            masks[pair['id']]=np.any(aa!=bb,axis=-1)
                        # Normalize canvas dimensions only, following existing same-output protocol.
                        g=np.asarray(Image.open(path.with_suffix('.png')).convert('RGB').resize((800,500)))
                        metrics.update(color_scores(ref,g,masks[pair['id']]))
                else:
                    metrics.update(text_cer=None,text_char_score=0.,text_exact_f1=0.,numeric_f1=0.,
                                   text_bbox_iou=0.,text_center_score=0.)
                    if pair['attribute']=='color':
                        metrics.update(roi_deltaE00=None,palette_deltaE00=None,roi_color_score=0.,palette_color_score=0.)
                row[side]=metrics
            atomic_json(dest,row);rows.append(row)
        print('fine existing',run,len(rows),flush=True)
    assert len(rows)==1152
    group=defaultdict(list)
    for row in rows:
        group[(row['task'],row['attribute'],row['run'])].append(row)
    summaries=[]
    score_names=['clip_fullcanvas','treebleu','text_char_score','text_exact_f1','numeric_f1',
                 'text_bbox_iou','text_center_score','roi_color_score','palette_color_score']
    baselines={(r['pair'],r['recipient']):r for r in rows if r['run']=='baseline'}
    for (task,attr,run),rr in sorted(group.items()):
        mm={}
        for metric in score_names:
            if metric not in rr[0]['a']: continue
            by_template=defaultdict(list)
            for r in rr:
                b=baselines[(r['pair'],r['recipient'])]; d,t=r['donor'],r['recipient']
                by_template[r['template_family']].append((r[d][metric]-r[t][metric])-(b[d][metric]-b[t][metric]))
            mm[metric]=float(np.mean([np.mean(v) for v in by_template.values()]))
        summaries.append(dict(task=task,attribute=attr,run=run,n=len(rr),effect=mm))
    atomic_json(ROOT/'existing_metrics.json',dict(state='completed',outputs=len(rows),
        render_failures=sum(r['render_state']!='rendered' for r in rows),summaries=summaries,
        note='retrospective; no L25 generated outputs; effect is donor-minus-recipient change versus baseline'))
    lines=['# 已有生成输出的细粒度补算','',
        '同一批1152个输出；原CLIP/TreeBLEU保留。数字为相对无干预输出的目标方向改善，越高越好。',
        '这是回溯分析，不是新独立测试；无L25生成，不能据此验证L25生成最优。文字来自渲染器，并非OCR。','',
        '|域/属性|层|CLIP|TreeBLEU|字符|完整文本|数字|框IoU|局部颜色|色板|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        if s['run']=='baseline':continue
        vals=[s['effect'].get(m) for m in ['clip_fullcanvas','treebleu','text_char_score','text_exact_f1','numeric_f1','text_bbox_iou','roi_color_score','palette_color_score']]
        lines.append('|'+s['task']+'/'+s['attribute']+'|'+s['run']+'|'+'|'.join('—' if v is None else f'{v:+.4f}' for v in vals)+'|')
    lines+=['','渲染失败：'+str(sum(r['render_state']!='rendered' for r in rows))+'/1152，保留分母，所有相似度记0，原始误差记null。',
        '局部颜色使用参考改变像素并集，仍受位置/形状误差影响；色板覆盖忽略位置，二者需一起看。',
        '文字框指标要求字符串完全相同，缺失文本记0，因此不能独立于文字识别解释为纯位置能力。']
    (ROOT/'existing_metrics.md').write_text('\n'.join(lines)+'\n')


def complete(split):
    pairs=read(ROOT/(split+'_manifest.json'))['pairs']
    rows=[read(p) for p in sorted((ROOT/split/'rows').glob('*.json'))]
    assert {(r['pair'],r['recipient']) for r in rows}=={(p['id'],s) for p in pairs for s in ['a','b']}
    assert len(rows)==192
    for r in rows:
        assert r['provenance']['protocol_sha256']==sha(ROOT/'protocol.json')
        for c in r['curves'].values(): assert len(c)==36 and np.isfinite(c).all()
    return rows


def summarize(rows,metric):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows: groups[r['task']+'/'+r['attribute']][r['template_family']][r['pair']].append(r['curves'][metric])
    result={}
    for group,templates in groups.items():
        curves=np.array([np.mean([np.mean(directions,axis=0) for directions in scenes.values()],axis=0)
                         for _,scenes in sorted(templates.items())])
        mean=curves.mean(axis=0); smoothed=np.convolve(mean,np.ones(3)/3,mode='same')
        result[group]=dict(curve=mean.tolist(),smoothed=smoothed.tolist(),peak=int(np.argmax(smoothed[3:35])+3),
                           templates=sorted(templates),template_curves=curves.tolist())
    return result


def freeze():
    rows=complete('dev')
    result={m:summarize(rows,m) for m in PRIMARY}
    immutable(ROOT/'dev_frozen.json',dict(state='frozen',protocol_sha256=sha(ROOT/'protocol.json'),
        metrics=result, selected_peaks={g:v['peak'] for g,v in result['local_directional_gain'].items()},
        dev_rows_sha256={p.name:sha(p) for p in sorted((ROOT/'dev/rows').glob('*.json'))}))
    print('Frozen new dev peaks',read(ROOT/'dev_frozen.json')['selected_peaks'],flush=True)


def stats(values):
    x=np.asarray(values);rng=np.random.default_rng(SEED)
    samples=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    signs=np.array(list(itertools.product([-1,1],repeat=len(x))))
    p=float(np.mean((signs*x).mean(axis=1)>=x.mean()-1e-12))
    return dict(effect=float(x.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
                one_sided_exact_sign_flip_p=p,clusters=len(x))


def report():
    frozen=read(ROOT/'dev_frozen.json'); rows=complete('test')
    metrics={m:summarize(rows,m) for m in PRIMARY}
    local=metrics['local_directional_gain']
    color=[]
    for task in ['chart','web']:
        cc=np.asarray(local[task+'/color']['template_curves']);color.extend((cc[:,25]-cc[:,8]).tolist())
    text=np.asarray(local['web/text']['template_curves'])
    webcolor=np.asarray(local['web/color']['template_curves'])
    assert local['web/text']['templates']==local['web/color']['templates']
    contrasts=[dict(name='color_L25_minus_L8_pooled',**stats(color)),
               dict(name='web_text_L8_minus_L25',**stats(text[:,8]-text[:,25])),
               dict(name='web_color_text_interaction',**stats(webcolor[:,25]-webcolor[:,8]+text[:,8]-text[:,25]))]
    order=sorted(range(3),key=lambda i:contrasts[i]['one_sided_exact_sign_flip_p']);running=0.
    for rank,i in enumerate(order):
        running=max(running,min(1.,(3-rank)*contrasts[i]['one_sided_exact_sign_flip_p']))
        contrasts[i]['holm_p']=running
    transfer={g:dict(dev_peak=frozen['selected_peaks'][g],test_descriptive_peak=v['peak'],
                    test_gain_at_dev=float(v['curve'][frozen['selected_peaks'][g]]),
                    L8_gain=v['curve'][8],L25_gain=v['curve'][25]) for g,v in local.items()}
    result=dict(state='completed',protocol_sha256=sha(ROOT/'protocol.json'),metrics=metrics,
                transfer=transfer,contrasts=contrasts,
                limitation='candidate-likelihood refinement only; not CLIP/TreeBLEU double dissociation or free generation verification')
    atomic_json(ROOT/'results.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,4,figsize=(16,7))
    for ax,(g,v) in zip(axs.flat,sorted(local.items())):
        ax.plot(v['curve'],label='local directional gain')
        ax.plot(metrics['final_directional_gain'][g]['curve'],label='final directional gain')
        ax.axvline(8,color='gray',ls=':');ax.axvline(25,color='gray',ls=':')
        ax.axhline(0,color='black',lw=.5);ax.set_title(g);ax.set_xlabel('decoder layer (zero based)')
    axs.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/'directional_curves.png',dpi=160);plt.close(fig)
    lines=['# VFL 细化属性定向验证','',
        '局部读出与最终读出分开；正增益表示更偏向供体的完整目标属性候选，并非自由生成正确率。',
        '开发96对/192方向，冻结后测试96全新场景对/192方向；所有36层均扫描。层号从0开始。','',
        '|组别|新dev候选|test描述峰|test@dev增益|L8增益|L25增益|','|---|---:|---:|---:|---:|---:|']
    for g,v in transfer.items():
        lines.append(f"|{g}|{v['dev_peak']}|{v['test_descriptive_peak']}|{v['test_gain_at_dev']:+.4f}|{v['L8_gain']:+.4f}|{v['L25_gain']:+.4f}|")
    lines+=['','## 预设候选层对比','', '|对比|差值|95%模板bootstrap CI|Holm p|','|---|---:|---|---:|']
    for c in contrasts:
        lines.append(f"|{c['name']}|{c['effect']:+.4f}|{c['ci95']}|{c['holm_p']:.4f}|")
    lines+=['','![全层定向增益]('+str(ROOT/'directional_curves.png')+')','',
        '旧L25/L8来自属性翻转率，本轮指标不同，候选可能改变。仅4个模板/域，网页单域精确单侧检验最小非零p=.0625，统计功效有限。',
        '新test还更换配色、文字和位置值；这是更严格的属性泛化验证，不能把变化只归因于模板。',
        '本轮不是宏观CLIP/TreeBLEU与细节指标功能分层的证明；候选概率、渲染指标及最终生成需分别解读。',
        '[已有输出细粒度补算]('+str(ROOT/'existing_metrics.md')+')']
    (ROOT/'results.md').write_text('\n'.join(lines)+'\n');print(json.dumps(transfer),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['setup','prepare','existing','freeze','report'],required=True)
    args=ap.parse_args();globals()[args.mode]()

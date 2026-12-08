"""CPU publication of live intervention evidence, including missing outputs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/layers/nonhuman_v1')
REPORT=Path('/storage/zjs/res/selection_v2/reports')
METRICS=['clip','clip_fullcanvas','treebleu','code_bleu','text_f1','note_position','color_hist_intersection']
RUNS=ROOT.parents[1]/'runs'


def load(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default


def evaluation_rows(folder):
    """Only per-generation metrics; renderer sidecars have a different schema."""
    for path in sorted(folder.glob('*.json')):
        if path.name=='summary.json' or path.name.endswith('.render.json'):continue
        row=json.loads(path.read_text())
        assert {'pair','recipient','donor','a','b','render_state'}<=row.keys(),str(path)
        yield row


def main():
    jobs=[]
    for path in sorted((RUNS/'queue').glob('10*.json')):
        if path.stem=='10_validate_attention':continue
        status=load(RUNS/'status'/path.name,{})
        spec=load(path,{})
        jobs.append(dict(id=path.stem,kind=spec.get('kind'),state=status.get('state','queued'),
                         gpu_indices=status.get('gpu_indices',[])))
    resource=load(RUNS/'resource_status.json',{})
    idle=[g['index'] for g in resource.get('gpu_inventory',[]) if not g['occupied']]
    calibration=load(ROOT/'reference_metric_calibration.json',{})
    pairs=load(ROOT/'pairs/manifest.json',{})
    historical=load(ROOT/'historical_pair_audit.json',{})
    bad_shape=sum(not r['same_shape'] for r in historical.get('pairs',[]))
    unchanged=sum(r['mean_rgb_change']==0 for r in historical.get('pairs',[]))
    base={}
    for r in evaluation_rows(ROOT/'evaluations/baseline'):
        base[(r['pair'],r['recipient'])]=r
    complete=[];availability=[];groups={}
    for layer in [6,18,30]:
        rows=[]
        for r in evaluation_rows(ROOT/f'evaluations/layer_{layer:02d}'):
            b=base.get((r['pair'],r['recipient']))
            if b is None:continue
            d,t=r['donor'],r['recipient']
            e={m:(r[d][m]-r[t][m])-(b[d][m]-b[t][m]) for m in METRICS}
            rows.append(dict(pair=r['pair'],attribute=r['attribute'],task=r['task'],recipient=t,effects=e,
                rendered=r['render_state']=='rendered',truncated=r['truncated']))
        availability.append(dict(layer=layer,evaluated=len(rows),rendered=sum(r['rendered'] for r in rows),
            truncated=sum(r['truncated'] for r in rows)))
        for attr in ['text','color','position','structure','all']:
            selected=[r for r in rows if attr=='all' or r['attribute']==attr]
            if selected:
                entry=dict(layer=layer,attribute=attr,n_directions=len(selected),
                    **{m:float(np.mean([r['effects'][m] for r in selected])) for m in METRICS})
                complete.append(entry)
    teachers=[]
    for p in (ROOT/'teacher').glob('*.json'):
        r=json.loads(p.read_text());teachers.append(r)
        key=r['attribute']
        groups.setdefault(key,[]).append([v['donor_preference_change'] for v in r['layers']])
    curves={k:np.mean(v,axis=0).tolist() for k,v in groups.items()}
    peaks={k:int(np.argmax(np.asarray(v)[3:])+3) for k,v in curves.items()}
    gpu_jobs=[j for j in jobs if j['kind']=='gpu' and j['id']!='101_layer_nonhuman_controls']
    state='waiting_idle_gpu' if not idle and any(j['state']=='queued' for j in gpu_jobs) and not any(j['state']=='running' for j in gpu_jobs) else 'exploratory_running'
    expected=2*len(load(ROOT/'pilot_manifest.json',{})['pairs'])
    outputs_complete=(len(base)==expected and all(r['evaluated']==expected for r in availability)
        and len(teachers)==expected and all(len(t['layers'])==36 for t in teachers))
    if outputs_complete:state='pilot_completed_not_confirmatory'
    info=dict(timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z'),state=state,
        human_part_skipped_by_user_for_this_study=True,human_visibility_gate_promoted=False,
        generation_layers=[6,18,30],baseline_evaluated=len(base),availability=availability,
        expected_directions_per_run=expected,pilot_outputs_complete=outputs_complete,
        directional_effects=complete,teacher_directions=len(teachers),teacher_curves=curves,teacher_peaks_excluding0_2=peaks,
        conclusion='No confirmed layer separation: exploratory synthetic pairs, few scene/template families, no independent confirmatory test.',
        jobs=jobs,idle_gpu_indices=idle,prepared_pairs=len(pairs.get('pairs',[])),reference_preparation_state=pairs.get('state'),
        historical_audit=dict(total=historical.get('total'),shape_mismatches=bad_shape,zero_pixel_change=unchanged),
        metric_semantics='CLIP native center crop and separately labelled fullcanvas padding; code BLEU lexical; normalized AST/DOM TreeBLEU; renderer text F1; color histogram; Note position')
    if curves or complete:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(13,4.5))
        for k,v in curves.items():axes[0].plot(range(36),v,label=k)
        axes[0].axvspan(-.5,2.5,color='grey',alpha=.15)
        axes[0].set(title='Teacher-forced attribute donor preference',xlabel='Decoder input boundary',ylabel='Log-prob preference change')
        if curves:axes[0].legend()
        for m in ['clip_fullcanvas','treebleu','text_f1']:
            entries=[e for e in complete if e['attribute']=='all']
            if entries:axes[1].plot([e['layer'] for e in entries],[e[m] for e in entries],marker='o',label=m)
        axes[1].set(title='Same generated output: exploratory effects',xlabel='Decoder input boundary',ylabel='Donor preference change (raw metric units)')
        if complete:axes[1].legend()
        fig.suptitle('Exploratory pilot only - curves are not proof of layer separation')
        fig.tight_layout();fig.savefig(ROOT/'layer_metric_pilot.png',dpi=160);plt.close(fig)
    atomic_json(ROOT/'summary.json',info)
    lines=['# 非人工层级实验：实时进展','',f"更新时间：{info['timestamp']}",'',
      '用户已要求跳过人工部分，先推进层级实验。本线不提升真实可见区域人工验收门，也不启动正式数据选择SFT。','',
      '## 实验范围','',
      '- 旧expF提供逐层观察入口；旧expG中层L12–24选样提升了HTML CLIP，但TreeBLEU未超过Random，尚不能说明整体/细节对应不同层。',
      '- 参考旧VFL/expF/expG，使用修正后的单层视觉hidden-state替换。',
      '- CPU独立准备图像、渲染、指标和报告；GPU独占空闲4090，项目最多6卡。',
      '- 首轮8组成对图（chart/web×文字/颜色/位置/结构），双向替换；L6/L18/L30自由生成，全36层另做属性log-prob扫描。',
      '- 扩展准备80组可控合成配对，仅20个参数场景、2类生成模板；不是80个独立模板，也不是新的Janus/Vinci测试。',
      '- 生成上限2048为资源/实现探索配置，截断单列；正式完整生成验证需要按截断情况统一扩展。','',
      '## 已通过的控制检查','',
      'self-swap logits及短生成一致；完整视觉入口和全部deepstack替换等价直接换图；span next-token shift数值核验通过。早层0–2有后续deepstack替换，单列探索；主要比较6/18/30。','',
      '## 当前输出','',f'- 自然基线已评测：{len(base)} 个方向输出。',
      f"- 受控配对图准备：{len(pairs.get('pairs',[]))}/80，状态 {pairs.get('state')}。",
      f"- 当前状态：{state}；空闲GPU：{idle}。无空闲卡时GPU作业排队，CPU校准/报告独立推进。",
      f'- 全层teacher-forced扫描已完成：{len(teachers)} 个方向。','',
      '| 层 | 已配对评测方向数 | 渲染成功 | 截断 |','|---|---:|---:|---:|']
    for r in availability:lines.append(f"| {r['layer']} | {r['evaluated']} | {r['rendered']} | {r['truncated']} |")
    if complete:
        lines+=['','## 首轮自由生成结果','',
          '下表为相对自然基线、向donor参考迁移的定向效应，正值表示更偏向donor；不同指标的数值不能跨列比较。每层16个方向来自8个配对、仅2个参数场景。','',
          '| 层 | 全图CLIP效应 | TreeBLEU效应 | 文本F1效应 |','|---|---:|---:|---:|']
        for e in complete:
            if e['attribute']=='all':lines.append(f"| {e['layer']} | {e['clip_fullcanvas']:+.5f} | {e['treebleu']:+.5f} | {e['text_f1']:+.5f} |")
        lines+=['','36层属性log-prob曲线探索峰值（排除0–2层）：'+str(peaks)+'。该曲线衡量给定代码上下文中的属性偏好，不是自由生成CLIP/TreeBLEU，也不能以峰值号差异宣称功能分离。','']
    if outputs_complete:
        lines+=['## 首轮结果解读','',
          '- 本轮64次自由生成（基线16次、三层各16次）和16个方向×36层扫描全部完成。64个输出均可渲染；L18有1个输出达到2048-token上限，仍需补算完整生成。',
          '- 自由生成的全图CLIP与文本F1均在L6/L18干预下出现较大迁移，在L30明显减弱；当前未出现“CLIP偏中层、文本偏另一层”的双重分离。',
          '- 属性log-prob曲线存在宽平台及不同衰减位置，峰值层号仅作探索。结构L8与附近层的差异极小，不能解释为精确关键层。',
          '- 本轮仅8个属性配对、共享2个参数场景/2类模板，没有独立确认测试和显著性证据。当前结论是尚不支持预设分层命题，不能据此断言所有层功能相同。','']
    lines+=['','## 指标敏感性校准（参考图对，不是层级结果）','',
      'Python TreeBLEU对前三种细节变化均可为1；标准CLIP会中心裁剪，因此另外记录白色补边保留全画布的clip_fullcanvas，保留原clip便于追溯。不能将CLIP预先等同纯宏观指标。','',
      '| 图对 | CLIP原裁剪 | CLIP全画布 | TreeBLEU | 文本F1 | 位置 |','|---|---:|---:|---:|---:|---:|']
    for r in calibration.get('rows',[]):
        c=r['cross'];lines.append(f"| {r['pair']} | {c['clip']:.4f} | {c.get('clip_fullcanvas',float('nan')):.4f} | {c['treebleu']:.4f} | {c['text_f1']:.4f} | {c['note_position']:.4f} |")
    lines+=['','已实测网页标题替换：原CLIP约1.0000，全画布CLIP约0.7960，文本F1约0.8571。原中心裁剪遗漏了标题变化区域；全画布CLIP对文字也很敏感，因此这些指标与宏观/细节能力不能一一等同。','']
    lines+=['',f"旧配对图审计：{historical.get('total',0)}组，其中{bad_shape}组尺寸不一致，{unchanged}组像素无变化；这些图不能直接作为合格干预样本。",'',
      '## 调度状态','', '| 作业 | 资源 | 状态 |', '|---|---|---|']
    for j in jobs:lines.append(f"| {j['id']} | {j['kind']} | {j['state']} |")
    lines += ['', '## 当前结论边界','',
      '尚无独立确认的整体/细节层级分离结论。teacher forcing属性曲线不等于真实CLIP/TreeBLEU曲线；原始不同指标量纲不能直接比较高低。',
      '已有Python TreeBLEU会归一化字符串/数字，文字、颜色或位置变化可能仍为1；先做指标敏感性检查，不能把指标无变化解释为模型未处理。',
      '文本为渲染对象F1代理，不是OCR/独立人工文字真值；颜色直方图不等于目标ROI色差；位置目前为固定Note锚点。',
      '后续需增加场景/模板、按组分dev/test、dev选层后锁定测试，并做双向分层统计和对照，才能检验双重分离。','']
    if outputs_complete:
        lines+=['## 接下来的执行顺序','',
          '1. 对L18截断例及匹配对照统一提高生成上限，补算并核查结论是否改变。',
          '2. 扩展独立场景/模板，分开dev/test；在dev选择候选层并冻结统计方案。',
          '3. 在独立test上对同一输出计算全图CLIP、TreeBLEU、文字、颜色、位置等指标，检验双重分离，避免只比较峰值层号。',
          '4. 当前磁盘空闲低于原100GiB运行门；新增GPU计算保持该限制，不自动降低或删除其他任务文件。','']
    else:lines+=['## 接下来的执行顺序','',
      '1. GPU空闲后自动并行运行：自然基线、L6/L18/L30自由生成、全36层属性扫描，最多5张卡；项目总上限6张。',
      '2. 每个生成作业完成后自动由CPU渲染并对同一输出评全部指标；保存失败与截断状态。',
      '3. 自动汇总定向迁移曲线，区分目标属性迁移与全面退化；首轮仅作实现与敏感性探索，不作显著性结论。',
      '4. 根据首轮截断/渲染率修正统一上限，再扩展独立场景与正式dev/test，锁层后做双重分离检验。','']
    if (ROOT/'layer_metric_pilot.png').exists():lines+=['![探索性层级曲线]('+str(ROOT/'layer_metric_pilot.png')+')','']
    for filename,title in [('reference_pairs.png','可控成对图'),('reference_metric_calibration.png','指标敏感性校准')]:
        if (ROOT/filename).exists():lines+=['!['+title+']('+str(ROOT/filename)+')','']
    lines += ['[实现控制]('+str(ROOT/'controls.json')+') · [指标敏感性]('+str(ROOT/'metric_validation.json')+') · [逐项结果]('+str(ROOT/'summary.json')+')','']
    (REPORT/'layer_metric_nonhuman_progress.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in info.items() if k not in ['teacher_curves','directional_effects']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    if not args.watch:main()
    else:
        previous=None;deadline=time.time()+86400
        while time.time()<deadline:
            statuses=[(p.name,load(p,{}).get('state')) for p in sorted((RUNS/'status').glob('10*.json'))]
            files=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for folder in ['evaluations','teacher'] for p in (ROOT/folder).rglob('*.json')]
            resource=load(RUNS/'resource_status.json',{})
            fingerprint=repr((statuses,files,[g['index'] for g in resource.get('gpu_inventory',[]) if not g['occupied']]))
            if fingerprint!=previous:main();previous=fingerprint
            final=load(RUNS/'status/107_publish_layer_pilot.json',{})
            if final.get('state') in ['succeeded','failed']:break
            time.sleep(30)

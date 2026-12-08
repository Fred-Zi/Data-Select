"""Readable completed-test interpretation plus restricted candidate accuracy."""
import copy
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

import vfl_fine_cpu as fine
from runtime import atomic_json


def main():
    result=fine.read(fine.ROOT/'results.json')
    assert result['state']=='completed'
    rows=fine.complete('test')
    audit=fine.read(fine.ROOT/'numeric_audit.json');assert audit['state']=='diagnosed'
    probe_rows=[]
    for r in rows:
        new=copy.deepcopy(r)
        for stage in ['local','final']:
            odds=np.array(r['curves'][stage+'_target_logodds'])
            new['curves'][stage+'_candidate_accuracy']=np.where(odds>0,1.,np.where(odds<0,0.,.5)).tolist()
        probe_rows.append(new)
    accuracy={m:fine.summarize(probe_rows,m) for m in ['local_candidate_accuracy','final_candidate_accuracy']}
    details={}
    for group,transfer in result['transfer'].items():
        peak=transfer['dev_peak'];details[group]=dict(**transfer)
        for metric,groups in accuracy.items():
            curve=groups[group]['curve']
            details[group][metric]={str(l):curve[l] for l in sorted({8,25,peak})}
    contrasts=result['contrasts']
    positive_separation=all(c['effect']>0 and c['ci95'][0]>0 and c['holm_p']<.05 for c in contrasts)
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    value=dict(state='completed',timestamp=stamp,dev_directions=192,test_directions=len(rows),
        test_layer_forwards=36*2*len(rows),details=details,contrasts=contrasts,
        fixed_L25_L8_separation_passed=positive_separation,
        warning='Two-attribute-candidate likelihood is restricted teacher-forced discrimination, not free generation accuracy or macro/fine functional localization',
        numeric_recovery='Only control projection selection changed; original BF16 scorer, tolerance, dev freeze, data and statistics unchanged')
    atomic_json(fine.ROOT/'interpretation.json',value)
    lines=['# 细化指标实验：完整独立测试结果','',stamp,'',
        '开发集192/192方向、独立测试192/192方向均完成，每个方向分别评分两个完整属性候选并扫描全部36层。',
        '本轮检验干预是否朝正确目标属性改变；与原来的“属性预测发生翻转”是不同指标。层号均从0开始。','',
        '## 当前判断','',
        ('预设L25颜色/L8文字的三个定向对比全部通过本轮统计门。仍只支持受控候选概率中的分离，不能扩展为宏观CLIP/TreeBLEU与细节指标的功能分层。' if positive_separation else
         '预设“颜色L25、网页文字L8”的三个定向对比未全部通过统计门，不能将原翻转率峰值解释为相应属性的唯一最优层。'),
        '文字的dev定向增益候选为图表L33、网页L29，test平滑曲线描述峰均为L33；这只反映本次代码候选概率探针。颜色的dev冻结层test原始增益均为负，局部候选正确率为50%，目前没有可靠的颜色最优层证据。',
        '网页文字L8相对L25的差值为正，但两层本身的定向增益均为负，因此不能将这个相对差值写成L8改善文字。',
        '下面的峰值仅描述本次定向概率指标；真正验证时使用dev冻结层，未根据test峰值重新选层。','',
        '|域/属性|dev冻结层|test描述峰|test@dev增益|局部候选正确率L8/L25|最终候选正确率L8/L25|',
        '|---|---:|---:|---:|---|---|']
    for g,v in sorted(details.items()):
        local=v['local_candidate_accuracy'];final=v['final_candidate_accuracy']
        lines.append(f"|{g}|{v['dev_peak']}|{v['test_descriptive_peak']}|{v['test_gain_at_dev']:+.4f}|{local['8']:.1%}/{local['25']:.1%}|{final['8']:.1%}/{final['25']:.1%}|")
    lines+=['','候选正确率：在供体/受体两个完整属性代码续写中，是否给供体候选更高概率，平分记0.5。它不是自由生成文字/颜色的正确率。',
        '局部读出是各层隐状态经最终norm与LM head的诊断；最终读出则允许后续decoder层继续计算。两者不能当成同一层功能证据。','',
        '|固定对比|平均差值|95%模板bootstrap CI|Holm p|','|---|---:|---|---:|']
    for c in contrasts:
        lines.append(f"|{c['name']}|{c['effect']:+.4f}|[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]|{c['holm_p']:.4f}|")
    lines+=['','每域只有4个模板簇；网页单域精确单侧检验的最小非零p=.0625，功效有限。测试同时更换场景、模板、文字、配色及位置值，泛化失败不能单独归因于层。','',
        '![全部层的局部与最终定向增益]('+str(fine.ROOT/'directional_curves.png')+')','',
        '## 与生成输出的细粒度评测一起看','',
        '此前1152个生成输出已补文字CER、完整标题、数字、文字框IoU/中心/尺寸、局部ΔE00和色板覆盖；同一输出保留原CLIP/TreeBLEU。',
        '已有合成生成输出的标题目标完全匹配率在L6/L8/L9/L18均为100%，不能区分L8唯一最优；这批生成没有L25。它与本轮候选概率采用不同输入协议，未混入同一统计检验。',
        '文字取自渲染器，是自动评测代理；没有声称完成OCR、独立人工标注或自然Janus/Vinci场景验证。','',
        '## 数值校验与恢复','',
        f"原test0校验失败：完整序列head计算为{audit['direct_full_head']['sum_logprob']:.6f}，原评分器为{audit['custom']['sum_logprob']:.6f}。",
        f"独立审计：最终归一化隐状态最大差{audit['final_normalized_hidden_max_error']}；匹配head矩阵形状后的模型参考值为{audit['matched_shape_model_head']['sum_logprob']:.6f}，与评分器一致；两路径argmax不一致数为{audit['argmax_disagreements']}。",
        '原因是BF16输出投影在不同矩阵形状下舍入不同。原失败记录保留；只修正参考校验的输出位置选择，未降低0.01阈值，未改原评分器、精度、dev峰值、测试样本或统计规则。',
        '四个补跑分片各自通过两个完整属性候选的模型参考概率校验及全部36层self-swap精确一致性检查。','',
        '- [统计原始报告]('+str(fine.ROOT/'results.md')+')',
        '- [标题与Note锚点指标]('+str(fine.ROOT/'role_metrics.md')+')',
        '- [1152输出细化指标]('+str(fine.ROOT/'existing_metrics.md')+')',
        '- [数值审计]('+str(fine.ROOT/'numeric_audit.json')+')']
    (fine.ROOT/'interpretation.md').write_text('\n'.join(lines)+'\n')
    # Add an up-to-date index without rewriting the historical completed metrics.
    index=fine.ROOT/'progress_and_metrics.md'
    old=index.read_text();marker='\n## 后续完整测试结果\n'
    old=old.split(marker)[0]
    index.write_text(old+marker+'\n'+stamp+'：开发与独立test均完成。参见[最新完整解释]('+str(fine.ROOT/'interpretation.md')+')。\n')
    print('Fine interpretation completed',details,flush=True)


if __name__=='__main__':main()

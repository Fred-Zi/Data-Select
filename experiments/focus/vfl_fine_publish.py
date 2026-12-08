"""Publish completed retrospective evidence without implying a new VFL result."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/storage/zjs/res/selection_v2/layers/vfl_fine_20261103')
RUNS=['baseline','layer_06','layer_08','layer_09','layer_18','layer_30']
LABELS=['None','L6','L8','L9','L18','L30']


def main():
    values=defaultdict(lambda:defaultdict(list))
    for run in RUNS:
        for path in sorted((ROOT/'roles'/run).glob('*.json')):
            row=json.loads(path.read_text());d=row['donor']
            if row['attribute']=='text':
                values[(row['task'],'headline_exact')][run].append(row[d]['headline_exact'])
            if row['attribute']=='color':
                values[(row['task'],'roi_color_score')][run].append(row[d]['roi_color_score'])
    assert all(len(values[(task,m)][run])==24 for task in ['chart','web'] for m in ['headline_exact','roi_color_score'] for run in RUNS)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for i,task in enumerate(['chart','web']):
        for j,(metric,label) in enumerate([('headline_exact','Target title exact match'),('roi_color_score','Target ROI color similarity')]):
            y=[np.mean(values[(task,metric)][run]) for run in RUNS]
            axs[i,j].plot(LABELS,y,marker='o');axs[i,j].set_title(task+': '+label)
            axs[i,j].set_ylim(-.03,1.03);axs[i,j].grid(alpha=.2)
            axs[i,j].set_xlabel('Existing intervention arm (no L25 generations)')
    fig.suptitle('Retrospective fine metrics on fixed v3 outputs; not new VFL layer selection')
    fig.tight_layout();fig.savefig(ROOT/'existing_fine_metrics.png',dpi=160);plt.close(fig)
    lines=['# VFL 候选层的细化指标：当前已完成与待验证','',
        '截至2026-11-03，本轮已完成已有1152个生成输出的细粒度补算，新增VFL定向验证已进入队列执行。',
        '旧的颜色L25、网页文字L8来自属性翻转率；翻转不等于改对。以下指标用于区分敏感性、正确性和渲染效果。','',
        '|对象|细化指标|回答的问题|当前状态|','|---|---|---|---|',
        '|标题文字|完全匹配、字符错误率/相似度、词F1|是否写对具体文字，而不只保留相似结构|1152输出已补算|',
        '|数字|整体数字F1、标题数字完全匹配|数值是否正确|已补算；尚无独立数字干预，不能定位数字处理层|',
        '|颜色|参考ROI ΔE00、色板覆盖|正确颜色是否出现、是否出现在正确像素区域|已补算；ROI仍受几何误差影响|',
        '|位置/尺寸|文字框IoU、中心误差、Note尺寸误差|内容相同的元素是否在正确位置且尺寸正确|已补算；Note只是单一锚点|',
        '|VFL目标方向|完整属性候选的对数概率差及相对baseline增益|换入供体视觉状态后，是否更偏向供体的正确属性|全36层dev/test GPU任务已提交|',
        '|VFL候选正确性|目标token准确率、完整候选teacher-forced正确性|改变的预测是否匹配正确目标|随新VFL任务计算；不是自由生成正确率|',
        '|宏观指标|全图CLIP、TreeBLEU|整体外观与代码结构|保留原输出上的同一套数值|','',
        '## 第一批实际结果','',
        '1. 标题细化显示：在已有输出上，两域L6/L8/L9/L18的目标标题完全匹配率均为100%，L30为0%，无干预对供体目标为0%。因此这批生成输出不能把L8与L6/L9/L18区分为唯一最优。',
        '2. 换色对图表局部颜色指标的目标方向改善约为+0.205至+0.211（L6/L8/L9/L18），而TreeBLEU改善为0。它说明TreeBLEU对这类颜色变化不敏感，不能据此确定颜色在哪层处理。',
        '3. 既有输出没有L25，不能从这批补算推断L25的最终生成颜色效果。新的VFL概率验证覆盖所有36层，局部读出与最终读出分别报告。','',
        '![已完成的同输出细化指标]('+str(ROOT/'existing_fine_metrics.png')+')','',
        '## 新验证执行规则','',
        '开发96对/192方向；冻结开发候选后，再测试96对/192方向。新test使用未用过的场景、开发集之外的模板、新文字/配色/位置值。',
        '所有36层均计算，层号从0开始；0–2保留原始DeepStack路径限制，不参与新候选选择。统计比较固定的L8/L25对比与交互，模板聚类bootstrap及多重校正，不以峰值层号不同代替分离检验。',
        '单域只有4个模板簇，精确单侧检验最小非零p=.0625，统计功效有限。新test同时改变属性值与模板，不能把差异只归因于模板。',
        '初次测试网页渲染超时已保留失败日志，CPU180秒超时重试成功；没有降低磁盘门、删除其他任务文件或修改科学指标。',
        '文字来源为渲染器对象，不是OCR或独立人工可见区域标注。当前结果尚不证明CLIP/TreeBLEU与细节指标的功能分层。','',
        '## 文件','',
        '- [已有输出全部细化指标]('+str(ROOT/'existing_metrics.md')+')',
        '- [标题与Note锚点指标]('+str(ROOT/'role_metrics.md')+')',
        '- [已冻结的新验证方案]('+str(ROOT/'protocol.json')+')',
        '- [已通过的指标校验]('+str(ROOT/'metric_validation.json')+')',
        '- [已通过的参考干预敏感性校验]('+str(ROOT/'reference_sensitivity.json')+')',
        '- 新VFL完成后生成results.md与directional_curves.png；当前是否完成以这些文件及统一队列状态为准。']
    (ROOT/'progress_and_metrics.md').write_text('\n'.join(lines)+'\n')
    print('Published',ROOT/'progress_and_metrics.md')


if __name__=='__main__':main()

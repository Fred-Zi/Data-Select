"""Exploratory side-by-side plots; does not change frozen VFL selection."""
import json
from pathlib import Path

import numpy as np

from runtime import atomic_json
from vfl_repeat_cpu import bootstrap

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101')


def main():
    d = json.loads((ROOT/'results.json').read_text())
    assert d['state'] == 'completed'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    summary = {}
    lines = ['# 原VFL全层扫描：峰值与稳定性', '',
        '主判据完全沿用原实验：局部flip_rate均值曲线，经3层平滑后取峰值。层号从0开始。', '',
        '下面90%响应范围是补充描述，不是新选层规则；峰值差异不直接等于不同功能的因果分工。', '',
        '| 任务/属性 | dev冻结层 | test峰值 | test中≥90%最高响应的层 | dev层保留的test最高响应 |',
        '|---|---:|---:|---|---:|']
    for i, task in enumerate(['chart', 'web']):
        for j, attr in enumerate(['text', 'color', 'position', 'structure']):
            group = task+'/'+attr
            dev = d['metrics']['dev']['flip_rate'][group]
            test = d['metrics']['test']['flip_rate'][group]
            curve = np.asarray(test['smoothed_curve'])
            band = np.where(curve >= .9*curve.max())[0].tolist()
            transfer = d['frozen_peak_transfer'][group]
            dp, tp = dev['peak'], test['peak']
            ratio = transfer['test_ratio_to_max']
            summary[group] = dict(dev_peak=dp, test_peak=tp, descriptive_90pct_layers=band,
                dev_peak_test_ratio=ratio,
                aligned_attribute_dev_peak=d['metrics']['dev']['aligned_attr_flip'][group]['peak'],
                aligned_attribute_test_peak=d['metrics']['test']['aligned_attr_flip'][group]['peak'],
                aligned_attribute_test_bootstrap=bootstrap(d['metrics']['test']['aligned_attr_flip'][group]['template_curves'])['peak_frequency'],
                final_response_test_peak=d['metrics']['test']['aligned_e2e_flip'][group]['peak'],
                local_bootstrap_peak_frequency=transfer['bootstrap']['peak_frequency'])
            lines.append(f'| {group} | {dp} | {tp} | {", ".join(map(str,band))} | {ratio:.1%} |')
            ax = axes[i, j]
            ax.plot(range(36), dev['smoothed_curve'], label=f'dev (L{dp})')
            ax.plot(range(36), curve, '--', label=f'test (L{tp})')
            ax.axvline(dp, color='gray', alpha=.5, ls=':')
            ax.axvspan(0, 2, color='gray', alpha=.12)
            ax.set_title(group)
            ax.set_xlabel('layer (zero-based)')
            ax.set_ylabel('local flip rate (3-layer mean)')
            ax.legend(fontsize=8)
    fig.tight_layout()
    path = ROOT/'figures/dev_test_comparison.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    lines += ['', f'![dev与test全层曲线对比]({path})', '',
        '| 任务/属性 | 原口径local峰值(test) | 对齐后属性峰值(dev→test) | 最终层全代码响应峰值(test) |',
        '|---|---:|---|---:|']
    for group, row in summary.items():
        lines.append(f'| {group} | {row["test_peak"]} | {row["aligned_attribute_dev_peak"]} → {row["aligned_attribute_test_peak"]} | {row["final_response_test_peak"]} |')
    lines += ['', '三个峰值衡量不同对象，不能互换。主结果仍为第一列；其余为属性定位/最终输出传导诊断。',
        '属性位置诊断的候选信号：颜色在chart/web两域均为L25→L25，test模板bootstrap峰值L25频率均100%；网页文字为L8→L8（96.45%）。',
        '图表文字L19→L8、网页位置L18→L20、结构部分结果不稳定，不把test峰值当作已经复现的选层结论。',
        '图表结构的属性峰值L0处在原实现DeepStack混合路径，不能据此认定L0负责结构。属性跨度短、局部未校准读出及合成模板也可能影响峰值。',
        '上述为dev冻结文件中已有的辅助指标的探索性解释，未预注册为主确认检验；翻转率不保证改成正确的目标属性。',
        '图表structure为子图布局变化，历史15对图的structure为图表类型变化，二者分别报告。',
        '本轮只定位VFL干预敏感性，未产生新的CLIP/TreeBLEU生成验证结果。',
        '历史15对图的图表类型、网页文字、网页颜色峰值均复现L19；三条曲线相关均>0.9999。',
        '新test包含96对场景、192个方向，每个方向完整扫描36层；每任务仅4个独立模板簇。',
        '所有峰值bootstrap分布见JSON；宽峰内几个层号的差异不应解释成明确的层级分离。', '',
        f'[完整指标结果]({ROOT}/results.md)', f'[历史复现图]({ROOT}/historical_reproduction.md)']
    (ROOT/'interpretation.md').write_text('\n'.join(lines)+'\n')
    atomic_json(ROOT/'interpretation.json', dict(state='completed', analysis='exploratory descriptive supplement',
        original_peak_selection_unchanged=True, groups=summary))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

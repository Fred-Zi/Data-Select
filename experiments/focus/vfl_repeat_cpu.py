"""CPU data audit, frozen peak selection, and reports for historical VFL repeat."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

from runtime import atomic_json, disk_reserve_gib

ROOT = Path('/storage/zjs/res/selection_v2/layers/vfl_repeat_20261101')
CODE = Path(__file__).resolve().parent
PY = '/storage/zjs/environ/conda-envs/ms-swift-env/bin/python'
QUEUE = Path('/storage/zjs/res/selection_v2/runs/queue')
OLD = Path('/storage/zjs/res/selection_v2/layers/template_disjoint_v3')
sys.path.insert(0, '/storage/zjs/code/eval_infer')
METRICS = ['flip_rate', 'aligned_flip_rate', 'attr_flip', 'aligned_attr_flip',
           'e2e_flip', 'aligned_e2e_flip', 'aligned_e2e_attr_flip', 'logit_delta']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def immutable(p, data):
    if Path(p).exists():
        assert read(p) == data, f'Frozen file differs: {p}'
    else:
        atomic_json(p, data)


def guard():
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < disk_reserve_gib()*1024**3:
        raise RuntimeError('VFL disk reserve: require at least20GiB')


def prepare():
    guard()
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', '/home/xzy/.cache/ms-playwright')
    from vfl_swap import make_samples, teacher_code_for
    from layer_followup_data import chart_source, web_source, span, ATTRS, FAMILIES, split_of
    from layer_study_cpu import subprocess_render, valid_render

    original = []
    for s in make_samples():
        teacher, other, kind = teacher_code_for('qwen3vlbase', s)
        assert teacher.strip()
        original.append(dict(id=s['key'], task='chart' if kind == 'chart' else 'web',
            attribute={'chart': 'structure', 'web_text': 'text', 'web_color': 'color'}[kind],
            historical=True, historical_kind=kind, historical_target_code=other,
            template_family=('chart/' if kind == 'chart' else 'web/')+s['id'],
            a=dict(image=s['img_t'], teacher_code=teacher, image_sha256=sha(s['img_t'])),
            b=dict(image=s['img_s'], image_sha256=sha(s['img_s']))))
    immutable(ROOT/'historical_manifest.json', dict(state='completed', split='historical', pairs=original,
        scope='Exact historical15 image pairs and base-model teacher code; original448px cap,6000char teacher cap'))
    dev = read(OLD/'dev_manifest.json')
    immutable(ROOT/'dev_manifest.json', dev)

    # Fresh scene indices, held-out template families; no previous generated test outputs reused.
    pairs = []
    for task, families in FAMILIES.items():
        for family in families:
            if split_of(task, family) != 'test':
                continue
            for scene in range(12, 24):
                guard()
                attr = ATTRS[scene % 4]
                key = f'{task}_{family}_{scene:02d}_{attr}'
                folder = ROOT/'test_pairs'/key
                folder.mkdir(parents=True, exist_ok=True)
                pair = dict(id=key, task=task, attribute=attr, template_family=task+'/'+family,
                            scene_family=task+'/'+family+'/'+str(scene), split='test',
                            source='controlled_synthetic_fresh_scene12to23',
                            scope='new scene instances, dev-disjoint templates; not natural Janus/Vinci')
                for side in ['a', 'b']:
                    code, loc = (chart_source if task == 'chart' else web_source)(family, scene, attr, side)
                    src = folder/(side+('.py' if task == 'chart' else '.html'))
                    if src.exists():
                        assert src.read_text() == code
                    else:
                        src.write_text(code)
                    image = folder/(side+'.png')
                    if not valid_render(image):
                        subprocess_render(src, task, image)
                    with Image.open(image) as opened:
                        assert opened.size == (800, 500)
                    pair[side] = dict(code=str(src), image=str(image), attribute_span=loc,
                                     code_sha256=sha(src), image_sha256=sha(image))
                ca, cb = [Path(pair[s]['code']).read_text() for s in ['a', 'b']]
                sa, sb = [pair[s]['attribute_span'] for s in ['a', 'b']]
                assert ca[:sa[0]] == cb[:sb[0]] and ca[sa[1]:] == cb[sb[1]:]
                aa, bb = [np.asarray(Image.open(pair[s]['image']).convert('RGB')) for s in ['a', 'b']]
                assert np.any(aa != bb), key
                pair['changed_pixel_fraction'] = float(np.any(aa != bb, axis=-1).mean())
                pairs.append(pair)
    test = dict(state='completed', split='test', pairs=pairs,
                templates=sorted({p['template_family'] for p in pairs}),
                scope='fresh controlled synthetic scenes12..23 on dev-heldout templates')
    immutable(ROOT/'test_manifest.json', test)
    assert len(dev['pairs']) == len(pairs) == 96
    assert set(dev['templates']).isdisjoint(test['templates'])
    previous_images = {p[s]['image_sha256'] for split in ['dev', 'test']
                       for p in read(OLD/(split+'_manifest.json'))['pairs'] for s in ['a', 'b']}
    assert previous_images.isdisjoint({p[s]['image_sha256'] for p in pairs for s in ['a', 'b']})
    for p in dev['pairs']+pairs:
        for s in ['a', 'b']:
            assert sha(p[s]['image']) == p[s]['image_sha256']
            assert sha(p[s]['code']) == p[s]['code_sha256']
    atomic_json(ROOT/'asset_validation.json', dict(state='passed', historical_pairs=15, dev_pairs=96,
        fresh_test_pairs=96, template_overlap=0, exact_image_overlap_with_previous_study=0,
        change_visible_in_every_pair=True, human_annotation_claimed=False))
    files = [CODE/'vfl_repeat_gpu.py', CODE/'vfl_repeat_cpu.py',
             Path('/storage/zjs/code/eval_infer/vfl_swap.py'),
             CODE/'runtime.py', CODE/'layer_followup_data.py']
    protocol = dict(state='frozen', revision='user-original-local-VFL-full36-v1',
        authority='User: 按我的方法重新做', model='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',
        layers=list(range(36)), zero_based=True, image_max_dimension=448, attention_implementation='eager',
        main_metric='Historical local flip_rate: layer-k hidden output -> final norm -> lm_head; argmax change on code cs:ce',
        peak_rule='Mean across samples of same task/attribute;3-point uniform convolution(mode=same,zero padding);argmax lowest-index tie',
        secondary_metrics=METRICS[1:],
        causal_alignment='Main preserves historical cs:ce; separate aligned metrics use cs-1:ce-1 predicting code cs:ce',
        early_policy='Primary exact historical boundary-only swap. Recipient DeepStack injections after0..2 retained; these boundaries reported with caveat',
        attribute_hit='Correct denominator over all attribute tokens; auxiliary target-set diagnostic, not exact target correctness',
        dev_selection='Select every task/attribute peak from dev using historical flip_rate; no fixed L18 and no shortlist',
        test_rule='Freeze dev peaks before running new test VFL. Scan all36 for confirmation; do not replace frozen peaks with test maxima',
        historical_role='Base-model pipeline reproduction; no assumption all five checkpoints are identical to current base',
        resources='CPU render/report separated; GPU supervisor max6, idle RTX4090 only, minimum20GiB free; running10%LoRA jobs unchanged',
        scope='Controlled synthetic VFL sensitivity, not proof of macro/fine CLIP/TreeBLEU double dissociation or natural-data generalization',
        scripts={p.name: sha(p) for p in files},
        manifests={s: sha(ROOT/(s+'_manifest.json')) for s in ['historical', 'dev', 'test']},
        bootstrap_seed=20261101, bootstrap_replicates=2000,
        independent_unit='template family; paired directions averaged before template averaging',
        failure_policy='Do not silently exclude missing/error rows; failed scan blocks completed report',
        prior_results='Previous v3 generation test already inspected; current test uses newly rendered scene indices12..23, inherited heldout template families')
    immutable(ROOT/'protocol.json', protocol)
    (ROOT/'execution_plan.md').write_text('''# 按原VFL方法重做\n\n主分析为0–35层逐层视觉隐藏状态替换，local flip_rate→同任务/属性均值→3层平滑→峰值。保留原索引口径，同时单列正确next-token对齐的敏感性分析，不固定L18。\n\n1. CPU：验证历史15对图，沿用96对dev，新增96对test场景并审计模板/图像隔离。\n2. GPU：36层自替换与直接logit读出对照；复跑历史15对，完整扫描dev（双向）。\n3. CPU：按dev冻结每类属性峰值。\n4. GPU：新test双向完整36层扫描。\n5. CPU：输出原始/平滑曲线、属性与最终层响应、峰值bootstrap稳定性、固定dev峰值的test检验，以及历史结果对照。\n\n本实验定位视觉干预敏感层。CLIP/TreeBLEU与细节指标分工仍需后续生成验证；不把峰值差异直接当作双重分离。无人工标注完成声明。\n''')
    print('Prepared15 historical +96dev +96fresh-test pairs; protocol frozen', flush=True)


def submit(name, kind, args, deps=()):
    spec = dict(kind=kind, min_free_gib=20, depends_on=list(deps),
                argv=[PY, '-u', *map(str, args)], monitor_stall_seconds=7200)
    if kind == 'gpu':
        spec['gpus'] = 1
    immutable(QUEUE/(name+'.json'), spec)


def launch():
    assert read(ROOT/'asset_validation.json')['state'] == 'passed'
    ctrl = '410_vfl_original_controls'
    submit(ctrl, 'gpu', [CODE/'vfl_repeat_gpu.py', '--mode', 'controls'])
    hist = '420_vfl_original_historical'
    submit(hist, 'gpu', [CODE/'vfl_repeat_gpu.py', '--mode', 'scan', '--split', 'historical'], [ctrl])
    devs = []
    for i in range(2):
        name = f'430_vfl_original_dev_{i}'
        devs.append(name)
        submit(name, 'gpu', [CODE/'vfl_repeat_gpu.py', '--mode', 'scan', '--split', 'dev',
                            '--shard', i, '--shards', 2], [ctrl])
    freeze = '440_vfl_original_freeze_dev'
    submit(freeze, 'cpu', [CODE/'vfl_repeat_cpu.py', '--mode', 'freeze'], devs)
    tests = []
    for i in range(2):
        name = f'450_vfl_original_test_{i}'
        tests.append(name)
        submit(name, 'gpu', [CODE/'vfl_repeat_gpu.py', '--mode', 'scan', '--split', 'test',
                            '--shard', i, '--shards', 2], [freeze])
    submit('460_vfl_original_report', 'cpu', [CODE/'vfl_repeat_cpu.py', '--mode', 'report'], [hist, *tests])
    print('Queuedcontrols,historical,2devshards,CPUfreeze,2testshards,CPUreport', flush=True)


def complete_rows(split):
    protocol = read(ROOT/'protocol.json')
    expected = {(p['id'], side) for p in read(ROOT/(split+'_manifest.json'))['pairs']
                for side in (['a'] if split == 'historical' else ['a', 'b'])}
    rows = [read(p) for p in sorted((ROOT/split/'rows').glob('*.json'))]
    assert {(r['pair'], r['recipient']) for r in rows} == expected, f'{split} incomplete: {len(rows)}/{len(expected)}'
    assert len(rows) == len(expected)
    for r in rows:
        assert r['provenance']['protocol_sha256'] == sha(ROOT/'protocol.json')
        for metric in METRICS:
            vals = r['curves'][metric]
            assert len(vals) == 36
            assert all(v is None or np.isfinite(v) for v in vals)
    return rows


def smooth(c):
    return np.convolve(c, np.ones(3)/3, mode='same')


def summarize(rows, metric='flip_rate'):
    # Equal-direction mean -> scene mean -> template mean -> equal-template mean.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        values = r['curves'][metric]
        if all(v is None for v in values):
            continue
        assert all(v is not None for v in values)
        groups[r['task']+'/'+r['attribute']][r['template_family']][r['pair']].append(np.asarray(values))
    out = {}
    for group, templates in groups.items():
        template_curves = np.asarray([np.mean([np.mean(dirs, axis=0) for dirs in scenes.values()], axis=0)
                                      for _, scenes in sorted(templates.items())])
        curve = template_curves.mean(axis=0)
        smoothed = smooth(curve)
        out[group] = dict(raw_curve=curve.tolist(), smoothed_curve=smoothed.tolist(),
                          raw_peak=int(np.argmax(curve)), peak=int(np.argmax(smoothed)),
                          template_curves=template_curves.tolist(), templates=sorted(templates),
                          equal_template_weight=True)
    return out


def freeze():
    rows = complete_rows('dev')
    metrics = {m: summarize(rows, m) for m in METRICS}
    peaks = {g: r['peak'] for g, r in metrics['flip_rate'].items()}
    immutable(ROOT/'dev_frozen_peaks.json', dict(state='frozen', protocol_sha256=sha(ROOT/'protocol.json'),
        peaks=peaks, metrics=metrics,
        dev_rows_sha256={p.name: sha(p) for p in sorted((ROOT/'dev/rows').glob('*.json'))}))
    print(json.dumps(dict(state='frozen', peaks=peaks)), flush=True)


def bootstrap(curves, seed=20261101):
    rng = np.random.default_rng(seed)
    x = np.asarray(curves)
    sampled = x[rng.integers(0, len(x), (2000, len(x)))].mean(axis=1)
    peaks = np.asarray([np.argmax(smooth(v)) for v in sampled])
    layers, counts = np.unique(peaks, return_counts=True)
    return dict(peak_frequency={str(k): float(v/len(peaks)) for k, v in zip(layers, counts)},
                pointwise_ci95=np.quantile(sampled, [.025, .975], axis=0).tolist(),
                caution='Only4 template clusters per task; peak stability descriptive, not proof of separation')


def plot(metrics, split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = ROOT/'figures'
    folder.mkdir(exist_ok=True)
    for metric in ['flip_rate', 'aligned_attr_flip', 'aligned_e2e_flip']:
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
        for i, task in enumerate(['chart', 'web']):
            for j, attr in enumerate(['text', 'color', 'position', 'structure']):
                ax = axes[i, j]
                group = task+'/'+attr
                d = metrics[metric][group]
                raw, sm = d['raw_curve'], d['smoothed_curve']
                ax.plot(range(36), raw, alpha=.35, label='raw')
                ax.plot(range(36), sm, label='3-layer mean')
                ax.axvline(d['peak'], color='darkorange', ls='--', label=f'peak L{d["peak"]}')
                ax.axvspan(0, 2, color='gray', alpha=.12)
                ax.set_title(group)
                ax.set_xlabel('decoder boundary (zero-based)')
                ax.set_ylabel(metric)
                ax.legend(fontsize=7)
        fig.suptitle(f'{split}: original VFL scan, all36 layers; gray0..2 = DeepStack caveat')
        fig.tight_layout()
        fig.savefig(folder/(split+'_'+metric+'.png'), dpi=150)
        plt.close(fig)


def report():
    guard()
    frozen = read(ROOT/'dev_frozen_peaks.json')
    assert frozen['protocol_sha256'] == sha(ROOT/'protocol.json')
    for name, digest in frozen['dev_rows_sha256'].items():
        assert sha(ROOT/'dev/rows'/name) == digest
    allrows = {s: complete_rows(s) for s in ['historical', 'dev', 'test']}
    metrics = {s: {m: summarize(rows, m) for m in METRICS} for s, rows in allrows.items()}
    oldrows = read('/storage/zjs/res/vfl/qwen3vlbase.json')
    old = {r['key']: r for r in oldrows}
    history = {}
    for group, curve in metrics['historical']['flip_rate'].items():
        kind = {'chart/structure': 'chart', 'web/text': 'web_text', 'web/color': 'web_color'}[group]
        before = np.mean([[r['flip_rate'][str(i)] for i in range(36)] for r in oldrows if r['kind'] == kind], axis=0)
        new = np.asarray(curve['raw_curve'])
        history[group] = dict(previous_peak=int(np.argmax(smooth(before))), repeated_peak=curve['peak'],
            curve_pearson=float(np.corrcoef(before, new)[0, 1]), max_abs_curve_difference=float(np.max(np.abs(before-new))))
    transfer = {}
    for group, peak in frozen['peaks'].items():
        test = metrics['test']['flip_rate'][group]
        c = test['smoothed_curve']
        transfer[group] = dict(dev_frozen_peak=peak, test_descriptive_peak=test['peak'],
            test_response_at_dev_peak=c[peak], test_max_response=max(c),
            test_ratio_to_max=c[peak]/max(c) if max(c) else None,
            bootstrap=bootstrap(test['template_curves']))
    for split in ['dev', 'test']:
        plot(metrics[split], split)
    result = dict(state='completed', timestamp=time.time(), rows={s: len(r) for s, r in allrows.items()},
        metrics=metrics, historical_comparison=history, frozen_peak_transfer=transfer,
        protocol_sha256=sha(ROOT/'protocol.json'), zero_based_layers=True,
        conclusion='VFL peak sensitivity only; CLIP/TreeBLEU-vs-detail double dissociation is not established by these curves',
        limitations=['Controlled synthetic templates; not natural Janus/Vinci validation',
            'Primary local flip has historical same-position readout; aligned diagnostics separate',
            'Early0..2 retain recipient DeepStack as original implementation',
            'Flip-rate peak means sensitivity, not best training layer or accuracy',
            'Only4 heldout templates per task; bootstrap descriptive'])
    atomic_json(ROOT/'results.json', result)
    lines = ['# 按原VFL方法重做：全部36层', '',
        '主结果：原口径局部flip_rate，同任务/属性求均值，3层滑动平均后取峰值。层号从0开始；未固定L18。', '',
        '| 任务/属性 | dev冻结峰值 | test描述性峰值 | dev层的test响应/最高响应 |', '|---|---:|---:|---:|']
    for g, r in sorted(transfer.items()):
        ratio = r['test_ratio_to_max']
        lines.append(f'| {g} | {r["dev_frozen_peak"]} | {r["test_descriptive_peak"]} | {ratio:.3f} |')
    lines += ['', '## 原15对图复跑', '', '| 任务 | 原峰值 | 复跑峰值 | 曲线相关 |', '|---|---:|---:|---:|']
    for g, r in history.items():
        lines.append(f'| {g} | {r["previous_peak"]} | {r["repeated_peak"]} | {r["curve_pearson"]:.4f} |')
    for split in ['dev', 'test']:
        for metric in ['flip_rate', 'aligned_attr_flip', 'aligned_e2e_flip']:
            lines += ['', f'![{split} {metric}]({ROOT}/figures/{split}_{metric}.png)']
    lines += ['', '注意：局部预测翻转率衡量视觉属性干预敏感性，不等于输出质量最优层。',
        '正确next-token对齐、属性位置翻转率、最终层翻转率作为分开的诊断，不混作主指标。',
        '本结果不直接证明宏观CLIP/TreeBLEU与细节的双重分离；后续需实际生成验证。',
        '数据是可控合成场景；无人工标注完成声明，不替代Janus/Vinci自然样本实验。']
    (ROOT/'results.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(state='completed', historical=history, peaks=transfer)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['prepare', 'launch', 'freeze', 'report'], required=True)
    args = ap.parse_args()
    globals()[args.mode]()


if __name__ == '__main__':
    main()

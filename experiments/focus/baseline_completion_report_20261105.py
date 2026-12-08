"""Produce reviewable status/evidence without upgrading smoke results to claims."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from runtime import atomic_json

OUT=Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')
ROOT=Path('/storage/zjs')


def read(name):
    path=OUT/name
    return json.loads(path.read_text()) if path.exists() else None


def link(name,label=None):
    return f'[{label or name}]({OUT/name})'


def main():
    OUT.mkdir(exist_ok=True)
    grand=read('grand.json');quality=read('quality.json');metrics=read('metrics.json')
    selector=read('instructiongpt4.json');audit=read('audit.json');matched=read('grand_matched.json')
    statuses={k:(v or {}).get('state','not_yet_finished') for k,v in [('grand',grand),('grand_matched',matched),('quality',quality),('metrics',metrics),('selector',selector),('audit',audit)]}
    lines=['# GraNd 与 InstructionGPT-4 补跑记录\n',
        '本轮目的是把此前的两样本梯度测试、官方缓存前向，推进到真实 Janus/Vinci 数据的打分、子集训练标签和选择。所有结果均为有界可行性试跑，不是百万池正式筛选或方法性能结论。\n',
        f'更新时间：{datetime.now().isoformat(timespec="seconds")}（Asia/Shanghai）。\n',
        '| 环节 | 当前状态 | 证据 |\n|---|---|---|']
    for key,name in [('grand','grand.json'),('grand_matched','grand_matched.json'),('quality','quality.json'),('metrics','metrics.json'),('selector','instructiongpt4.json'),('audit','audit.json')]:
        lines.append(f'|{key}|{statuses[key]}|{link(name)}|')
    lines+=['\n## GraNd\n',
        '使用 Qwen3-VL-8B 原始预训练 checkpoint，逐条反传监督答案的平均 next-token NLL，对**完整参与参数梯度**取 L2 范数，按范数从大到小、ID 作为平分规则排序；没有用 LoRA 梯度替代全参数梯度。保留 BF16 前反向和 FP32 平方、FP64 累加。\n',
        '变体名为 `GraNd-Qwen3-pretrained-single-checkpoint`：尚不是原方法 early-training、多随机种子平均的完整复现，也没有生成两套全量数据的正式 10% 清单。\n']
    verification={}
    if grand and grand['state']=='completed':
        rows=grand['results'];assert len(rows)==40 and len({r['id'] for r in rows})==40
        assert all(r['norm']>0 and r['parameters_with_gradient']>8_000_000_000 for r in rows)
        lines+=['|数据池|真实候选|10%预算|选中 ID|\n|---|---:|---:|---|']
        for dataset,pool in grand['selection'].items():
            assert pool['candidate_count']==20 and pool['budget']==2
            lines.append(f'|{dataset}|20|2|{pool["selected_ids"]}|')
        chosen={d:[r for r in rows if r['id'] in s['selected_ids']] for d,s in grand['selection'].items()}
        lines.append('\n这批有界候选中，Janus 的两个入选样本均为短文本 manim，Vinci 的两个均为 SVG。该观察提示正式比较应锁定共同任务/模态配额和损失归一化，不能把这份无约束小池排名直接当作正式10%清单。\n')
        verification['grand_selected_metadata']=chosen
        old=json.loads((ROOT/'res/selection_v2/baseline_smoke_20261104/grand_status.json').read_text())
        lookup={r['id']:r['norm'] for r in rows}
        checks=[dict(id=r['id'],previous=r['full_parameter_gradient_norm'],current=lookup[r['id']],
            relative_difference=abs(lookup[r['id']]/r['full_parameter_gradient_norm']-1)) for r in old['results']]
        verification['grand_previous_two_example_comparison']=checks
        lines.append(f'\n40/40 梯度分数均有效，已完成精确预算筛选；耗时 {grand["seconds"]:.1f} 秒（模型依赖导入等待不计入该脚本计时），GPU 峰值分配 {grand["peak_gpu_gib"]:.2f} GiB。原两条样本的新旧分数对照见 {link("verification.json")}。\n')
    if matched and matched['state']=='completed':
        assert len(matched['results'])==360 and len({r['id'] for r in matched['results']})==360
        lines+=['\n### 与 InstructionGPT-4 使用同一有图候选池\n',
            '针对40条探针的模态混杂问题，进一步在两池各180条、与InstructionGPT-4完全相同的有图 chart/web 候选上打分；每池选18条。大梯度张量分块求平方范数以降低临时显存，分数定义不变。\n',
            '|池|候选|预算|梯度有效数|\n|---|---:|---:|---:|']
        for dataset,s in matched['selection'].items():
            assert s['candidate_count']==180 and s['budget']==18 and len(set(s['selected_ids']))==18
            lines.append(f'|{dataset}|180|18|180|')
        previous={r['id']:r['norm'] for r in grand['results']}
        differences=[abs(r['norm']/previous[r['id']]-1) for r in matched['results'] if r['id'] in previous]
        verification['matched_vs_40_shared_rows']=dict(count=len(differences),max_relative_difference=max(differences))
        lines.append(f'\n360条完整参数梯度均有效，峰值分配显存 {matched["peak_gpu_gib"]:.2f} GiB。具体分数及选择ID见 {link("grand_matched.json")}。它仍是单预训练checkpoint的有界适配，不是完整GraNd多seed复现。\n')
    lines+=['\n## InstructionGPT-4\n',
        '**先更正此前的依赖说明：** 官方 `cc_sbu_align_test/full_score.py` 使用的是 `OpenAssistant/reward-model-deberta-v3-large-v2`，不是 ImageReward。此前报告及生成脚本的这处错误已更正。\n',
        '原方法是质量指标与多模态特征 → 30 个子集分别微调并在验证集评估 → 用这些真实训练标签拟合 attention selector → 按图像特征做 spectral clustering 后按分数选取。不能用官方旧语料的缓存或手造标签替代目标数据训练。参见[论文 §2 与附录A](https://arxiv.org/html/2308.12067v2)、[官方代码](https://github.com/waltonfuture/InstructionGPT-4)。\n',
        '本轮明确命名为 **`InstructionGPT4-Qwen3-LocalJudge-DevNLL` 适配版本**，不称严格原版复现。\n',
        '- 每池 180 条真实 train 样本：Janus 的 chart/web_generate、Vinci 的 chart/web 各 90 条；按最短完整输入采样，限制 4096 token，无截断；各样本来自不同冻结 group。\n',
        '- 每池分成 30 个互不重叠、每个 6 条的任务均衡子集。每个子集从完全相同的 base/LoRA 初始状态和全新优化器开始，做一次实际 LoRA 更新；有界试跑关闭 dropout 以固定梯度。\n',
        '- 质量标签是更新后在固定两条独立 calibration dev 上**真实测得的负平均代码 NLL**。另两条 dev 留作选择后的独立检查；不读取 test。它不是原论文 VQA 准确率，也不是 CLIP/TreeBLEU 生成性能标签。\n',
        '- 官方 ViT-bigG-14 CLIP、DeBERTa reward、字符长度指标实际重算。这里的 CLIP 衡量输入图像与代码响应文本的相似度，用作筛选输入指标；保留 first10 dot-separated sentences/77-token 原始限制，训练输入不截断。代码语料上的 CLIP/reward 指标本身存在域偏移。\n',
        '- GPT-4 评分由本地 Qwen3 文本评分替换，保存原始整数输出；没有请求外部 API，也不把本地分数写成 GPT-4 分数。响应文本特征由 Qwen3 替代 Llama2，CLIP 图像特征仍用原 bigG。\n',
        '- 调用未经修改的官方 Selector 类，明确传入 sequence-first 布局，避免官方 train.py 的 batch_first=False 输入混淆。每模态 PCA6 使用统一 train 坐标系；24 个子集拟合、6 个子集只作报告检查；特征和标签的标准化仅拟合训练折。\n',
        '- Spectral clustering K=10，按最大余数分配精确 10% 整数预算，按浮点分数排序。上述布局、标准化、预算处理均属于适配改动。\n']
    if quality:
        lines.append(f'本地评分已完成 {quality["local_judge_count"]} 条；每池真实子集训练标签数量：{ {d:r["trials"] for d,r in quality["datasets"].items()} }。原始标签见 {link("janus_quality_labels.json")}、{link("vinci_quality_labels.json")}。\n')
    if selector:
        lines+=['|数据池|候选|子集训练标签|选中|留出子集 RMSE|常数基线 RMSE|Pearson|\n|---|---:|---:|---:|---:|---:|---:|']
        for dataset,r in selector['datasets'].items():
            assert r['candidate_count']==180 and r['quality_label_trials']==30 and r['budget']==18
            assert len(set(r['selected_ids']))==18
            lines.append(f'|{dataset}|180|30|18|{r["validation_rmse"]:.6f}|{r["validation_constant_baseline_rmse"]:.6f}|{r["validation_pearson"]}|')
        lines.append('\n**当前泛化检查未通过：两池的留出RMSE均高于常数预测基线。** 训练误差降低但留出表现差，存在过拟合迹象；Janus留出Pearson还是负值。因而这里只确认训练前反向和预算筛选链路可执行，不把当前选择器视为已验证有效的质量排序器。\n')
        lines.append(f'每池完整分数、训练曲线及清单：{link("instructiongpt4_janus/result.json")}、{link("instructiongpt4_vinci/result.json")}。\n')
    if audit and audit['state']=='completed':
        lines+=['\n### 选择后的独立 dev 检查\n',
            '在未用于质量标签的 dev 样本上，分别检查 InstructionGPT-4适配版18条、同池GraNd18条与固定seed42 Random18 做一次等预算 LoRA 更新后的 NLL。它验证选中数据可进入 SFT，样本数和更新数不足以比较方法优劣。\n',
            '|池|更新前 NLL|InstructionGPT-4适配版|GraNd单checkpoint|Random|\n|---|---:|---:|---:|---:|']
        for dataset,r in audit['datasets'].items():
            lines.append(f'|{dataset}|{r["before"]["mean_nll"]:.6f}|{r["methods"]["instructiongpt4_adapted"]["after"]["mean_nll"]:.6f}|{r["methods"]["grand_single_checkpoint"]["after"]["mean_nll"]:.6f}|{r["methods"]["random_seed42"]["after"]["mean_nll"]:.6f}|')
        lines.append(f'\n具体逐样本结果见 {link("audit.json")}。三种选择方案的两池native ID清单已导出，见 {link("native_export.json")}，规模均为该180条试跑候选的18条。\n')
    lines+=['\n## 资源与后续边界\n',
        '新增 GPU 任务最多并行两张空闲卡，CPU 数据准备/下载/选择器训练单独入队；不共享繁忙 GPU，磁盘保留 20 GiB，不改动原 Janus/Vinci Random10% SFT 作业和冻结协议。\n',
        '下载恢复记录：原 Xet 任务自适应降到单并发、约240KB/s，已主动中止并保留日志；保存其连续前缀后，使用16个 HTTP Range 线程续传剩余字节，使用前必须通过官方固定 revision 的整文件 SHA-256。原621任务的-9是本次主动恢复操作，不是训练报错。传输记录见 download_recovery_plan.json / download_recovery_progress.json / download.json。\n',
        '若作为正式主表基线，还需要预先冻结 GraNd 的 early-training/seed 协议、足量 warmup/标签训练和完整长度支持策略；InstructionGPT-4 原版仍需真正 GPT-4 质量评分、对应文本编码器以及按目标任务生成指标评估的充分子集训练标签。当前适配版不能代替严格复现，也没有证明选择质量。\n',
        '另一个全池限制是原版 spectral clustering 的成对相似度：180条试跑可以精确计算，百万级密集 N×N 不可直接照搬；正式全池需要另行冻结可扩展策略，采用 ANN/分块近似时应明确标记近似版本，不能用本次小池成功宣称全池可直接运行。\n']
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code/selection_v2').glob('baseline_completion*20261105.py')}
    jobs=[]
    for p in (ROOT/'res/selection_v2/runs/status').glob('*20261105*.json'):
        job=json.loads(p.read_text())
        if any('baseline_completion_' in str(arg) for arg in job.get('argv',[])):
            jobs.append(job)
    events=[]
    for job in jobs:
        if job.get('kind')=='gpu':
            events.append((job['started_at'],len(job.get('gpu_indices',[]))))
            if 'finished_at' in job:events.append((job['finished_at'],-len(job.get('gpu_indices',[]))))
    active=peak=0
    for _,change in sorted(events,key=lambda e:(e[0],e[1])):
        active+=change;peak=max(peak,active)
    assert peak<=2, ('Additional GPU concurrency exceeded',peak)
    gpu_seconds=sum(j.get('finished_at',__import__('time').time())-j['started_at'] for j in jobs if j.get('kind')=='gpu')
    lines.append(f'本轮已记录的新增 GPU 分配总时间（含导入/加载/等待，按卡相加）约 {gpu_seconds/3600:.3f} 卡时；最大并发 {peak} 张。\n')
    input_hash=hashlib.sha256((OUT/'instruction_manifest.json').read_bytes()).hexdigest() if (OUT/'instruction_manifest.json').exists() else None
    verification.update(statuses=statuses,source_sha256=source_hashes,instruction_manifest_sha256=input_hash,jobs=jobs,
        additional_gpu_allocated_seconds=gpu_seconds,
        additional_gpu_peak_concurrency=peak,disk_free_gib=shutil.disk_usage(OUT).free/2**30,
        strict_instructiongpt4_original_complete=False,generated_test_metrics=False)
    atomic_json(OUT/'verification.json',verification)
    (OUT/'completion_report_zh.md').write_text('\n'.join(lines))
    print(json.dumps(statuses),flush=True)


if __name__=='__main__':main()

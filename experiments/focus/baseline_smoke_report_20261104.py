"""Build an evidence-linked Chinese report from completed probes, no GPU."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from runtime import atomic_json

ROOT=Path('/storage/zjs');OUT=ROOT/'res/selection_v2/baseline_smoke_20261104';CODE=ROOT/'code/selection_v2'

def read(name):return json.loads((OUT/name).read_text())
def link(name,label=None):return f'[{label or name}]({OUT/name})'

def main():
    inventory=read('environment_inventory.json');features=read('features_status.json');selection=read('selectors_status.json')
    sf=read('self_filter_status.json');influence=read('influence_status.json');coincide=read('coincide_status.json')
    dt=read('datatailor_guarded_status.json');tg=read('tive_budget_guard_status.json');ig=read('instructiongpt4_status.json');grand=read('grand_status.json')
    assert all(j['state']=='completed' for j in [features,selection,sf,influence,coincide,dt,tg,grand])
    assert all(r['state']=='passed' for r in features['results'])
    assert all(len(j['selected_ids'])==2 for j in dt['datasets'].values())
    assert all(len(j['selected_ids'])==2 for j in tg['datasets'].values())
    samples=read('manifest.json')['examples']
    names=['Random','Length','EL2N','Perplexity','GraNd','TIVE','InstructionGPT-4','Self-Filter','COINCIDE','ICONS','DataTailor']
    # Record every independent paper comparator, plus ablations and conceptual
    # controls separately, rather than treating a related-work citation as a run.
    catalog=dict(paper='https://arxiv.org/html/2502.12119v5',version='v5 2026-08-28',
        main_selection_baselines=names,reference=['Full-Finetune'],added_unique=['ScalSelect'],
        requested_additions_already_present=['DataTailor','Self-Filter'],unique_comparators=12,
        table2_ablations=['Deep Layer','Middle Layer','Shallow Layer','High Correlation','Moderate Correlation',
                         'Low Correlation','Last Token','Avg Pooling'],
        multimodal_ablation=['Multimodal PRISM','Visual-only PRISM'],
        table3_conceptual_controls=['Random selection','Raw cosine redundancy','PRISM','Top-PC removal + cosine',
            'Whitening / Mahalanobis-style correction','Centered k-center / farthest-point sampling','CLIP-feature selection'],
        conceptual_controls_not_claimed_as_quantitative_paper_runs=True)
    atomic_json(OUT/'baseline_catalog.json',catalog)
    jobs=[];events=[]
    for number in ['610','611','612','613','614','615','616']:
        for path in (ROOT/'res/selection_v2/runs/status').glob(number+'_baseline*.json'):
            row=json.loads(path.read_text());jobs.append(row)
            if row.get('started_at') and row.get('finished_at'):
                events.extend([(row['started_at'],1),(row['finished_at'],-1)])
    active=peak=0
    for _,delta in sorted(events):active+=delta;peak=max(peak,active)
    resource=json.loads((ROOT/'res/selection_v2/runs/resource_status.json').read_text())
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob('baseline_smoke_*20261104.py'))}
    sources={}
    for p in (OUT/'sources').glob('*.html'):sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    evidence=dict(state='completed',generated_at=datetime.now().astimezone().isoformat(),catalog=catalog,
        counts=dict(Counter(s['dataset'] for s in samples)),features=features['extraction_counts'],
        methods=dict(Random='real subset passed',Length='real scoring passed',Perplexity='real code-NLL passed',
            EL2N='real token error passed',GraNd='two-real-example full-parameter score only',
            TIVE='Qwen3 dim256 real-gradient pipeline passed; original floor budget failed; explicit budget variant passed',
            **{'InstructionGPT-4':'official selector forward on bundled original features only; target-data pipeline blocked',
               'Self-Filter':'Qwen3 LoRA joint weighting + official distance filter passed',
               'COINCIDE':'Qwen3 substituted proxy + spherical clustering + transfer + official MMD passed',
               'ICONS':'Qwen3 dim256 SGD gradients + frozen dev + official influence consensus passed',
               'DataTailor':'native task/shape-adapted original arithmetic invalid; explicit numeric/budget guard variant passed',
               'ScalSelect':'Qwen3 adapted features + unmodified official denseSVD CUR passed',
               'PRISM':'Qwen3 adapted features + exact v5 aggregate passed'}),
        jobs=jobs,max_concurrent_added_gpu_jobs=peak,authorized_added_gpu_limit=2,
        current_active_jobs=resource['active'],disk_free_gib=round(shutil.disk_usage(ROOT).free/2**30,2),disk_reserve_gib=20,
        code_sha256=hashes,source_html_sha256=sources,
        isolated_dependencies=str(OUT/'vendor'),shared_python_environment_modified=False,
        formal_training_scope='unchanged Janus70111 and Vinci132884 Random10% LoRA SFT; no100% training started',
        no_test_rows_used=True,no_external_scoring_api_called=True)
    assert peak<=2
    assert not any(name.startswith(('610_','611_','612_','613_','614_','615_','616_')) for name in resource['active'])
    atomic_json(OUT/'summary.json',evidence)
    md=[];add=md.append
    add('# PRISM 全部对比基线及三篇附加方法：本地可行性核查\n')
    add(f'更新：{evidence["generated_at"]}。本报告区分论文清单、代码运行、目标模型适配和完整复现；小样本通过不代表筛选质量提高。\n')
    add('## 1. 结论\n')
    add('PRISM 主表有 **11 种数据选择基线**。附加的 DataTailor、Self-Filter 已在主表中，新增 ScalSelect 后共 **12 种独立对比方法**；PRISM 本身另计。Full-Finetune 是参考训练，不是第13种选择算法。来源：[论文 v5 §4.1、Table1](https://arxiv.org/html/2502.12119v5#S4.SS1)。\n')
    add('已实际测试两套数据各20条训练样本：基础分数、ScalSelect、PRISM、Self-Filter、COINCIDE、ICONS 的相应适配链路通过；DataTailor、TIVE 的原始流程暴露了数值/取整问题，另有明确标名的修正版通过。GraNd 只验证了两条样本的完整参数梯度分数。InstructionGPT-4 只通过官方选择器及官方缓存特征的前向测试，尚未跑通我们的语料筛选。\n')
    add(f'本次新增 GPU 任务实测最多同时占用 **{peak} 张**，未超过授权的2张；结束后测试卡全部释放。CPU 检查/聚类/选择与 GPU 任务分开运行。磁盘当前空闲 **{evidence["disk_free_gib"]} GiB**，保留门仍为20 GiB。现有两项10%训练继续运行。\n')
    add('## 2. 全部方法、实测范围与当前可用性\n')
    add('| 方法 | 信号/流程 | 本次实测 | 当前判断 |\n|---|---|---|---|')
    table=[
      ('Random','固定种子随机选择','Janus/Vinci各20→2','直接可用；已有Random10%训练'),
      ('Length','user指令token数','40条真实文本打分并输出ID','可用；只去绑定图片占位，不删字面代码标签'),
      ('EL2N','目标代码token概率误差L2的均值','40条真实样本，正确causal shift','可用；未做全池排名'),
      ('Perplexity','监督代码mean NLL的指数','40条真实样本，逐块计算logits','可用；未做全池排名'),
      ('GraNd','每样本loss对参与参数的梯度范数','每池1条，约87.67亿参与参数','分数计算可行；未做早期训练/多seed平均及全池选择'),
      ('TIVE','warmup→梯度投影→任务/实例价值→软采样','每池20训练+独立dev；官方选择代码','适配链路通过；原始取整未满足预算，另有ExactBudget版本'),
      ('InstructionGPT-4','质量指标+多模态特征→训练选择器','官方模型+8条官方缓存特征前向','我们的数据端到端未跑通；缺新指标和目标质量标签'),
      ('Self-Filter','CLIP特征→模型/score-net联合学习→难度+近邻惩罚','36条CLIP-L14；每池3次联合更新；官方dist_filter','Qwen3-LoRA适配版通过；不是已收敛的难度打分器'),
      ('COINCIDE','多层MSA特征→球面聚类→可迁移性/密度→MMD','36条；每池4类；官方聚类/transfer/MMD核心','COINCIDE-Qwen3代理替换版通过；未复现TinyLLaVA代理'),
      ('ICONS','训练/独立dev梯度→影响矩阵→跨任务投票','20+5和20+4；每池输出2个训练ID','Qwen3/SGD/dim256适配通过；不是正式8192维实验'),
      ('DataTailor','hidden-state熵、聚类唯一性/代表性、自适应任务预算','40条完整统计及原始三阶段代码','原版输出不合格；NumericBudgetGuard变体通过'),
      ('ScalSelect（附加）','指令到视觉attention保留90%质量→CUR杠杆分数','28条支持样本；官方原始dense-SVD选择器','特征适配后通过；原生顺序不支持样本单列'),
      ('PRISM（参照）','视觉特征减语料均值→精确聚合冗余','36条；与显式两两计算核对','v5适配通过；本地旧Pearson实现与v5分开标识')]
    for row in table:add('| '+' | '.join(row)+' |')
    add('\nLength取长优先、PPL取低优先、EL2N取高优先是本次接口测试的明确配置，不能据此声称复现PRISM主表的所有排序方向、训练时点或结果。代码入口能import/显示help也未当作筛选流程通过。\n')
    add('## 3. 数据、预算与评测边界\n')
    add(f'证据：{link("manifest.json","真实样本清单")}；{link("features_status.json","逐样本特征/损失")}；{link("selectors_status.json","原始选择结果")}。样本来自已冻结的train划分，按预先列出的任务/模态取较短序列，完整长度不超过4096，**没有截断训练样本**。这是有意控制成本的接口测试，不能外推到32K长样本或全部任务/多图场景。正式训练32K协议保持不变。\n')
    add('| 数据池 | 训练样本 | 任务 | PRISM有图支持 | Scal原生顺序支持 |\n|---|---:|---|---:|---:|\n| Janus |20|demo、python_chart、web_generate、web_edit、无图manim，各4条|16|8|\n| Vinci |20|python_chart、web、svg、latex，各5条|20|20|\n')
    add('ScalSelect 的 user 文本若全在图片之前，causal attention 无法看到图片；保留原顺序并明确标为unsupported。Janus无图样本也不伪造视觉分数。Self-Filter/COINCIDE本次仅测试单图支路。PRISM/Scal/Self-Filter/COINCIDE的原生支持集合不同，支持集合内的小样本10%还涉及floor/min1，**这些名单不构成公平的性能对比，也不替换正式10%训练名单**。\n')
    add('ICONS使用冻结dev中的Janus5条、Vinci4条，按任务各1条，与本次候选train的ID和group均不交叠。未读取test样本。TIVE本身用训练梯度估计任务/实例价值；dev梯度只供ICONS。\n')
    add('正式统一比较仍须沿用共同支持/共同fallback规则和精确全局10%预算；固定任务配额会改变DataTailor/TIVE原生任务分配，须标Controlled，不能沿用“忠实原版”的名称。现有训练是Janus70,111和Vinci132,884条Random10% LoRA SFT；本次未启动100%训练。\n')
    add('## 4. 三篇附加方法的具体核查\n')
    add('### ScalSelect\n')
    add('依据：[官方仓库](https://github.com/ChangtiWu/ScalSelect)，本地重点核对 `representation_utils.py` 和 `cur.py`。用真实Qwen3视觉token和原生user位置提取第一decoder层特征，attention累计90%保留包含跨过阈值的那个token；随后直接调用官方CUR函数，保留center/std/row-L2以及90%奇异值能量设置。\n')
    add('官方dense-SVD在小样本通过，但百万级不能直接以小样本耗时外推。已有精确Gram优化的等价性验证可复用；若换randomized-SVD等近似，需要另标ScalSelect-approx。Qwen3 deepstack下本次边界明确为首decoder输出、deepstack加和之前。\n')
    add('### DataTailor\n')
    add('依据：[官方仓库](https://github.com/Yuqifan1117/DataTailor)，重点核对 `modeling_llama.py` 的隐藏态SVD以及三阶段选择脚本。仅替换N、真实任务边界和比例后，原流程可执行，但两池各20条uniqueness均出现非有限值；原始最终数量分别1和0，目标均为2。不是“程序退出0就成功”。\n')
    add('原因是本次聚类为单例或完全相同特征的零距离簇，唯一性式的分母为0；不同任务逐个floor又丢失预算。`DataTailor-Qwen3-NumericBudgetGuard`仅对可证零离散簇定义uniqueness=0，并在原有 `n_task*mean(tau)^2` 权重上做最大余数分配；两池各返回2个有限结果。原失败和修正版均保留。当前提取基于base模型，仍不同于官方嵌入训练过程中的特征轨迹。\n')
    add(f'证据：{link("datatailor_guarded_status.json")}；原始失败见上述selectors文件。全量组内Ward和pairwise距离为O(N²)，必须评估最大真实任务组的内存；随机分片、ANN或KMeans替换不能继续叫原版DataTailor。\n')
    add('### Self-Filter\n')
    add('依据：[官方仓库](https://github.com/RayRuiboChen/Self-Filter)。选择论文正式CLIP分支，锁定 `openai/clip-vit-large-patch14`，每个模态各768维、拼接1536维；未用ViT-B/32替代。直接复用官方USER/ASSISTANT文本构造，Janus系统消息以显式SYSTEM前缀保留；CLIP固有77-token截断单独记录。Transformers5返回feature对象的接口通过局部适配读取pooler_output，不改共享环境。\n')
    clip_rows=read('clip_feature_status.json')['results']
    add(f'本次{sum(r["clip_text_truncated"] for r in clip_rows)}/{len(clip_rows)}条触发CLIP文本长度上限；SYSTEM前缀也是显式适配选择，可能占据有限文本窗口。正式实验需要冻结并披露该文本特征策略，不能把输入图文特征理解为覆盖全部代码。\n')
    add('用Qwen3-LoRA与线性score-net联合更新，逐token权重和变长分母遵循官方加权loss；每套数据独立重置adapter/optimizer。每次目标adapter及score-net梯度均非零，score-net参数实际改变。之后直接抽取并执行未修改的官方 `dist_filter`（gamma=1、10近邻）。Janus16支持样本选1、Vinci20选2；只证明链路可运行，3步不足以得到可用于结论的难度排名。\n')
    add(f'证据：{link("clip_feature_status.json")}、{link("self_filter_status.json")}、{link("self_filter_janus/state.json")}、{link("self_filter_vinci/state.json")}。Scores分支另依赖ImageReward/GPT指标，本次未请求外部评分。\n')
    add('## 5. 其余复杂基线的核查\n')
    add(f'**TIVE/ICONS：** 已使用真实监督代码loss做warmup和逐例反传；TRAK0.1.3的原始BasicProjector/Rademacher在任务私有目录安装，投影维度仅为smoke设置256（正式原配置8192），不是用图像embedding冒充梯度。每池20条训练样本、8%取整为2条warmup，仅1次更新；ICONS直接调用官方影响矩阵和投票代码，输出各2个训练ID。{link("influence_status.json")}。\n')
    add(f'TIVE原始逐任务floor实际分别只选1和0条；`TIVE-Qwen3-dim256-ExactBudget`保留均值梯度范数任务权重和q=.001软采样，显式换最大余数分配后各选2条。{link("tive_budget_guard_status.json")}。这不等于完整warmup、8192维或多checkpoint影响估计已完成。官方ICONS/旧LLaVA训练入口与当前Transformers5的导入不兼容，已记录原始错误，运行的是局部目标模型适配。\n')
    add(f'**COINCIDE：** 五层attention o_proj输入的vision/text均值经过tanh和归一化，再拼接；Qwen3代理替代TinyLLaVA，维度和原生视觉位置明确适配。使用官方FAISS球面聚类、可迁移性计算和GPU greedy-MMD，两个池均输出支持集合内预定数量，transfer均有限。聚类在CPU做，未以不同聚类算法冒充原实现。{link("coincide_status.json")}。该测试不验证原小模型代理的节省成本或原始10K-cluster规模。\n')
    add(f'**GraNd：** 每池1条完整参与参数反传并计算范数，分别 {grand["results"][0]["full_parameter_gradient_norm"]:.5f} / {grand["results"][1]["full_parameter_gradient_norm"]:.5f}；精度为BF16反传、FP32平方、FP64累加。未只算LoRA或最后lm_head并冒称全参数GraNd；也未完成early-training多seed期望。{link("grand_status.json")}。原定义可见[Data Diet论文](https://papers.nips.cc/paper/2021/hash/ac56f8fe9eea3e4a365f29f0f1957c55-Abstract.html)。\n')
    add(f'**InstructionGPT-4：** 官方预训练Selector在8条官方cc_sbu_align缓存特征上输出有限分数。该缓存不是Janus/Vinci，不能拿这次前向通过说明我们的筛选完成。新语料仍缺CLIP/DeBERTa reward/GPT指标以及训练子集后获得的目标模型质量标签；官方包含30子集训练评估和selector重训，不能只换JSON路径。2026-11-05核对full_score.py后，更正此前误写的ImageReward：这里实际使用OpenAssistant/reward-model-deberta-v3-large-v2。{link("instructiongpt4_status.json")}；[官方流程](https://github.com/waltonfuture/InstructionGPT-4)。\n')
    add('## 6. 论文其余对照与来源\n')
    add('Table2的层深、相关性高/中/低、Last Token/Avg Pooling，以及附录的Multimodal/Visual-only PRISM，均为方法消融，不再计作外部baseline。它们已完整录入机器清单，本次不把这些层深消融当作用户VFL层功能实验的替代。\n')
    add('附录Table3还讨论raw cosine、top-PC removal、whitening/Mahalanobis、centered k-center/farthest-point、CLIP-feature selection。这是适用性分析，不是同一张定量成绩表。本次前四种几何诊断已在真实PRISM特征上得到有限分数或样本ID；CLIP实际特征已取得，但论文该行没有规定唯一筛选目标，本次未捏造一种“官方CLIP-feature selection”。\n')
    add('PRISM论文30%预算针对视觉支路且保留text-only；其Rel列按各方法可用指标计算。不能把原表比例或Rel当作我们统一全池10%和统一CLIP/TreeBLEU评测的直接成绩。版本说明见[附录C](https://arxiv.org/html/2502.12119v5#A3)。\n')
    add('| 官方实现 | 锁定commit | 本地路径 |\n|---|---|---|')
    for name,repo in inventory['repositories'].items():
        remote=repo.get('remote',repo.get('repository',''));commit=repo['commit'];p=repo.get('path',str(CODE/'references/TIVE_source_20261104'))
        add(f'| [{name}]({remote.removesuffix(".git")}) | `{commit}` | [{name}源码]({p}) |')
    add('\nPRISM本地仓库已有历史修改且Pearson式实现不同于v5；本次v5分数来自独立精确实现并与显式pairwise核对。TIVE git克隆超时后改取官方固定commit的raw源码，已保存provenance。其余官方源码未改tracked文件；运行产生的pycache与局部适配文件不算官方发布内容。\n')
    add('## 7. 后续正式接入的顺序\n')
    add('1. 将已通过的Random/Length/PPL/EL2N/PRISM/ScalSelect接入共同支持集合、共同fallback和精确10%预算；统一冻结方向、打分checkpoint与tie规则。\n2. 用更大真实训练子集检查DataTailor零离散保护和TIVE整数预算变体，保留名称后缀；同时做逐任务内存和流式存储估算。\n3. Self-Filter增加足够warmup并从同一base重置后再做最终SFT；TIVE/ICONS恢复正式投影维度和预先冻结的warmup/验证协议；COINCIDE明确是否采用原小代理或Qwen3替换版。筛选额外训练成本全部计入。\n4. GraNd先确定early-training/seed设置和全池反传成本；InstructionGPT-4在取得目标质量标签前只列为未完成的附加方法，不能填伪指标或用别的选择器代名。\n')
    add('以上是正式接入清单，不是已启动的全池选择或额外SFT。当前两项Random10%训练的文件、模型与checkpoint未被改动。\n')
    add('## 8. 复核入口与失败记录\n')
    add(f'{link("summary.json","机器汇总（含资源、代码哈希、任务时间）")}；{link("baseline_catalog.json","完整论文方法清单")}；{link("environment_inventory.json","依赖与官方导入检查")}；[本次脚本目录]({CODE})。\n')
    add('新脚本按 `baseline_smoke_*_20261104.py` 命名；原始日志在 `/storage/zjs/res/selection_v2/runs/logs/610…616_baseline…log`，CPU日志在本报告目录。未把失败覆盖成成功：610记录decoder hook维度错误，612记录原始Self-Filter文本构造不支持SYSTEM消息，614记录dev长样本在eval模式禁用checkpoint后OOM；修正分别为保留batch维、显式SYSTEM适配、仅关闭Dropout同时保留decoder checkpoint，后续任务全部完成。DataTailor原始数学非有限和TIVE预算失败也保留。\n')
    add(f'环境：Python {inventory["python"]}、Torch {inventory["versions"]["torch"]}、Transformers {inventory["versions"]["transformers"]}；FAISS/TRAK仅加到 `{OUT}/vendor`，不更改训练环境依赖。本次所有新增GPU工作已结束。\n')
    path=OUT/'baseline_feasibility_report_zh.md';path.write_text('\n'.join(md))
    print(path)

if __name__=='__main__':main()

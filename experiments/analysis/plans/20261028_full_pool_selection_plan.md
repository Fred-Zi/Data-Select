# 全量多模态代码数据选择与分层机制实验计划

日期：2026-10-28（Asia/Shanghai）  
状态：用户于 2026-10-28 批准执行 P0–P4；GPU 与 CPU 任务分开并行调度，同一时间最多使用 6 张空闲 RTX 4090，不占用其他用户已有任务。P5/P6 仍为后续扩展。

## 1. 目标与需要回答的问题

围绕统一的 Qwen3-VL-8B-Instruct，分别以 JanusCode-800K 和 VinciCoder-1.6M-SFT 的公开全量为候选池，先完成 10% 数据选择，再扩展 5%、20%、30%、40%。研究同时回答：

1. 引入 JanusCode 后，现有发现能否跨数据来源成立？
2. 整体视觉/代码指标与文字、颜色、位置等细粒度指标，是否对不同 decoder 层的干预呈现不同敏感性？
3. 将 focus 的相关区域限定为输入图中实际可见的部分后，排名、可解释性和筛选效果如何变化？
4. **focus-bottom + 中间层 L12–24** 是否优于全层 bottom、同层 top、随机及公开选择方法？
5. 方法的收益能否超过评分、渲染、额外训练带来的开销？

不预设“高 focus 一定好”“低 focus 一定难”或“宏观与细节一定分层”。新实验允许得到无差异、负结果或仅部分指标改善。

## 2. 已有证据及本轮必须修正的条件

现有 expD/expE 已说明 domain 构成是重要混杂因素；同 domain 预算下 Random 是强基线。expG 的中层 top 改善部分 HTML 指标，但没有证明它在两个任务上全面优于随机。新方案将其作为动机，重新评分与训练，不沿用旧排名证明新方法有效。

静态阅读现有代码发现以下问题，批准后先处理：

| 当前问题 | 对新实验的要求 |
|---|---|
| 450k scorer 用 `:n_vis` 当视觉 key，包含前缀并漏掉部分真实视觉 token | 由真实 image token 位置提取，并与 processor 的模态标记交叉断言 |
| 一维注意力直接 resize，未恢复图像 patch 的二维网格 | 根据真实 `image_grid_thw`、merge size 和图像顺序还原 |
| all 与逐层 focus 的 min-max/量化流程不同 | 全部统一原始 float attention，先算每层分数再求层均值 |
| GT bbox 不等于最终可见像素；网页截图和全页高度可能不一致 | 以原图 viewport/crop 为坐标基准，加入裁剪、透明度、遮挡处理 |
| 旧 E 各臂选完再过滤大图，造成实际预算不一致 | 所有训练合法性检查在排名前统一完成 |
| 旧 holdout 只针对早期子池排除训练样本 | 对两套全量重新做污染检查，重新固定划分 |
| 局部评测会取模型间共有文件、失败写白/黑图或静默删样本 | 固定所有模型共同测试清单、显式状态、固定分母 |
| VFL teacher forcing 的 logits/label 对齐及属性命中统计有偏差 | 修正 next-token shift、属性 span 和负对照后才能做机制结论 |

相关入口：[全层评分](/storage/zjs/code/eval_infer/score_syntax_focus_450k.py)、[逐层评分](/storage/zjs/code/eval_infer/score_layer_focus_450k.py)、[语法相关区域](/storage/zjs/code/eval_infer/syntax_relevance_worker.py)、[SVG热图](/storage/zjs/code/eval_infer/build_svg_heatmaps_336.py)、[VFL干预](/storage/zjs/code/eval_infer/vfl_swap.py)。旧脚本可提供组件，不直接原样启动。

## 3. 数据接入、全量定义与划分

### 3.1 两套独立主实验

| 候选池 | 已核实的原始记录数 | 原始数量下的 10% 参考值 | 本轮定位 |
|---|---:|---:|---|
| JanusCode-800K | 803,101 | 80,310 | 新接入全量数据；含多种模态和任务 |
| VinciCoder-1.6M-SFT | 1,507,981 | 150,798 | 使用本地全量数据，核对 revision 与来源 |

Janus 的公开数据卡七个 split 是任务域：web_generate、demo、web_edit、svg、manim、python_chart、wolfram；不是 train/dev/test。其 schema 是 uuid/category/messages/images。Vinci 本地 `dataset_info.json` 的 train 元数据为 1,507,981 条，与当前公开统计一致；旧报告中其他数量需要对照 revision 审计。

来源：[JanusCode 数据卡](https://huggingface.co/datasets/QiushiSun/JanusCode-800K/blob/main/README.md)、[VinciCoder 全量数据](https://huggingface.co/datasets/DocTron-Hub/VinciCoder-1.6M-SFT)。

“全量”指从公开全量建立候选清单，再在共同清理、去重和划分后的候选池中选择；不先随机缩成 450k 或原来的 150k。正式分母为审计后的候选数 N，预算为 floor(pN)，同时公布相对原始数据的保留率。原始规模只用于资源参考，不冒充最终训练条数。

主实验先分别训练两套来源，以观察方法能否迁移；联合池实验放在比例曲线之后，需先处理跨来源重复。

### 3.2 全量 manifest

每条样本记录：dataset/revision、原始文件与行号、uuid、source/project/url（可得时）、task/domain、generation/edit/refinement、输入/目标模态、输入图数量、代码语言、完整历史、监督答案、图像 hash、标准化代码 hash、近重复组、图像/文本 token 数、训练合法性、focus 支持状态、渲染/对齐状态及原因。

必须区分输入图与答案渲染图；编辑任务保留合法的原始代码和编辑指令，不能把答案提前放入模型输入。Janus 的文本任务不能伪造输入图，也不能因无图赋 0 分混进 bottom。

### 3.3 无图、编辑、动画和暂不支持的任务

整个语料保留在候选清单中，按 task × modality × focus-supported 分层。对于重建型 image→code，GT 渲染与输入图经过对齐后可构建语法区域；对于编辑任务，目标新代码渲染通常不等于输入旧图，须使用可靠的输入侧代码/元素映射，否则标记为 focus 不适用。

第一轮采取明确的共同支路：无输入图、缺少可信输入侧映射、暂不支持渲染器的样本，由所有受控选择方法使用相同 seed 的共同随机子集；四个 focus 臂的这部分 ID 完全一致。支持区域内才比较不同排名。各分层预算保持相同比例，不把不支持部分全部删除。

在排名前冻结共同支持集合：同条样本的 all/mid 分数必须全部有效，多图默认要求全部被指定为模型输入的图都能建立可信映射并评分；首轮不临时挑掉难评分的某张图。任意一项失败就统一进入共同支路，四个 focus 臂不能使用各自不同的有效集合。全量评分完成后统一汇总状态、冻结配额，再一次性生成所有子集；训练前新增 NA 必须共同修正清单，不能仅对单臂补样。

需同时报告：全语料训练结果、focus 可计算部分占比、共同支路占比、有图且可对齐子池的诊断结果。该协议属于受控适配；若补做某 baseline 在全部样本上自主选样的原生版本，单列结果，不与固定支路版本混称。

### 3.4 去重与测试污染

先预留外部 benchmark，再将两套语料联合建立来源项目/网页/代码谱系及近重复的全局组，在全局组上划分训练、开发、内部测试，最后分别提取两个来源的候选池。同一全局组不能在 Janus 训练、却出现在 Vinci 测试，反之亦然。使用精确图像 hash、pHash、标准化代码 hash；阈值仅在开发样本上确定。两套语料有共同数据来源，具体重叠率尚未测量，不以 UUID 不同代表互斥。

内部默认每来源预留约 1% 开发集、1% 测试集，以组为单位分层取整；稀有任务尽可能保留开发/测试覆盖，组过少时报告不可稳定估计。候选 N 在预留后冻结。内部测试至少报告 chart、web、svg 及所有达到可评测覆盖条件的其他任务。

现有 holdout200/holdout400 只作历史连续性附表；对全量重查后才能使用。外部 ChartMimic、Design2Code 也必须与全量清单做污染审计，测试集不参与阈值选择或 selector 调参。

## 4. 可见区域 focus 的正式定义

### 4.1 “不显示的删去”的操作含义

默认解释为：从 focus 的元素清单和 relevance mask 中剔除不显示的元素/像素。原始训练代码保留，避免移除布局依赖、SVG defs/use、clip-path 等仍影响可见结果的代码。删除训练代码属于另一项冗余剪枝实验，不与本轮混合。

可见性以输入图片对应的实际截图/画布为准：屏外部分、裁剪外部分、display:none、visibility:hidden、祖先透明度为 0、完全遮挡、未绘制 artist 均不贡献 relevance；部分可见只保留实际可见部分。输入原图里的白边若本来存在则保留；模型预处理人工补边不能当成实际可见内容。空白背景不被强行补成“相关元素”。

### 4.2 分任务方案

| 类型 | 可见区域来源 | 必须检查 |
|---|---|---|
| HTML/Web | 原 viewport/DPR 下的 DOM、绘制顺序、可见像素贡献 | 祖先 opacity、overflow、clip-path、屏外、遮挡、异步资源；不能只判断自身 style/bbox |
| matplotlib | 实际 renderer、artist 路径与文字覆盖、clip/zorder/alpha | axes 裁剪、隐藏 artist、tight bbox、dpi、figsize；不能用满 bbox 当最终像素 mask |
| SVG | 实际渲染器的 transform/viewBox/clip/mask/alpha 与元素映射 | scale/rotate、非零 viewBox 原点、defs/use 的真实绘制、遮挡 |
| LaTeX/TikZ/图表扩展 | 最终 PDF/图像可见绘制，再与输入对齐 | PDF bbox 只是候选框；越界、白字、遮挡、字体与裁剪差异 |
| 编辑/多图/动画 | 逐张输入图的可见区域及可靠输入侧映射 | 不能把目标新画面覆盖到旧图；静态图的结论不外推为视频时序结论 |

先建立透明度/裁剪/遮挡的合成真值集和真实审核集。难例用保持布局的逐元素差分或绘制 ID pass 验证像素贡献。生产实现可使用快速规则加可疑元素差分核验，但须量化其与审核真值的误差；未通过就继续改进，不将 bbox 近似称为严格可见真值。所有 GT 重渲染必须通过输入图对齐检查；不通过的样本进入共同支路，不给低分。

### 4.3 视觉 token、query 与分层口径

1. 每张图按实际 image token positions、processor 网格和 merge size 还原 attention；多图分别映射。Qwen3-VL 当前通常是 smart resize，不假设有 letterbox，实际变换必须记录。
2. 主 query 定为完整输入 prefill 的末有效 token，通常是 assistant generation header 的末 token，不包含 GT 答案；断言它位于所有待评分输入图 token 之后。这样也兼容文本在前、图片在后及交错多图。保留 first_text 为独立敏感性对照：它通常只看到类似“You”的提示前缀，不能声称理解了后续完整指令。保存 decoded query 和位置。
3. 评分使用原始 float attention；min-max 和 uint8 仅供显示。每层用相同 heads 聚合、可见掩码和归一化，再对层求均值。
4. 以相同坐标变换将有效图像域 V 和可见 relevance 高值区域 T 投影到真实 patch 网格，采用面积占比，不在放大后的 uint8 热图上重新排序。T 默认取 V 中 relevance 最高的 10% 面积；正 relevance 不足时仅使用正区域，记录真实面积。阈值相同的并列区域按面积分配，避免按像素扫描顺序偏置。

内存方案必须可执行：正式提取只保留所需 query→vision 行及分层聚合，逐层流式释放；使用经核验的 query-only attention 提取，保留相同的 RoPE、GQA、mask、softmax 与缩放定义。不能在长上下文中返回全部 36 层完整 attention 矩阵。ScalSelect 所需 instruction queries 分块处理。先在短序列上与完整 eager attention 数值对齐，再用于全量；P2 冻结多图总视觉 token 和上下文上限，禁止因不同臂 OOM 而临时采用不同评分器。

令 A_lj 为层 l 对 patch j 的视觉注意力，v_j、t_j 为 patch 中 V、T 的面积占比：

```text
F_l = [sum_j(A_lj * t_j) / sum_j(A_lj * v_j)]
      / [sum_j(t_j) / sum_j(v_j)]

F_all = mean(F_l, l = 0..35)
F_mid = mean(F_l, l = 12..24)   # 0-based，含两个端点，共13层
```

均匀注意力时 F≈1。T 为空、有效注意力分母为 0、渲染失败、平坦无信息或对齐失败均记录 NA，不能排进 bottom。多图先分别计算，再按有效图像面积聚合；无可评分输入图进入共同支路。

中层范围预先固定，不在测试集上寻找最佳层。视觉塔 deepstack 的 [8,16,24] 与语言 decoder 的 L12–24 是不同坐标，所有结果明确标层类型及 0-based 编号。

敏感性只在开发/诊断阶段比较 top-area=5/10/20%、first_text/完整输入末 token、均匀/固定语义权重；这些诊断不额外增加首轮 SFT。主实验冻结 q=10% 和统一权重规则，避免为结果调公式。

## 5. 先验收可视化，再做全量评分

首先交付 16–24 张重点示例，覆盖两个来源、chart/web/svg、可得的其他类型，以及随机、预览高/低分和失败难例。另建立不少于 200 个真实审核样本的分层清单，人工审核后冻结。

每例固定六栏：

1. 原输入图，标可见元素框及 ID。
2. 元素可见性：保留、部分裁剪、隐藏/完全遮挡的不同颜色。
3. 实际可见 relevance mask；同时列被排除元素和原因。
4. 真实 patch 网格与注意力，可切换 early/mid/late/all。
5. relevance 与 attention 叠加，放大文字/细线等关键 ROI。
6. F_all/F_mid、query、网格尺寸、有效面积、坐标变换、对齐置信度。

框用于解释，focus 实际按 mask 计算。固定包含完全屏外、部分截断、祖先 opacity=0、overflow:hidden、遮挡、SVG transform/clip-path、chart axes clip、长网页仅首屏等情况。

验收标准：

- 合成样本中，隐藏/完全遮挡元素 relevance 为 0；部分可见仅保留真实贡献。
- 原图地标与 patch/mask 坐标一致；均匀 attention 的 F 误差 ≤1e-5；平移/缩放的解析样例不产生索引错位。
- 真实审核样本的可见区域宏平均 IoU 目标 ≥0.85，至少 95% 示例无明显框错位或隐藏元素误计；按任务披露失败率，达不到时不启动该类型的正式 focus 排名。
- 对比旧/新实现的排名相关性及 top/bottom 重叠；修正前结果单列，不能把实现修复、query 变化、可见性变化混成同一因素。

这是计划内的质量门。批准本计划后可开展这一步；展示样例供审阅。除用户另要求逐阶段确认，达到预定标准即可继续已批准阶段，失败时只暂停依赖该条件的工作。

## 6. Baseline 适配结论与范围

### 6.1 四篇指定方法

| 方法 | 原方法的信号 | 是否需要额外训练 | 适配判断与约束 | 首轮建议 |
|---|---|---|---|---|
| PRISM | 目标模型第1层视觉表示；全池居中后计算平均相关冗余，选低冗余 | 否 | 可忠实适配；使用精确 O(Nd) 聚合，不能建立 N² 矩阵；本地末层 text+image pooling 不冒充最新版 visual-only | 主基线 |
| ScalSelect | 第1层 instruction→vision attention 选择视觉表示，再以主子空间 leverage score 排名 | 否 | 可适配 Qwen3-VL；保持真实 instruction/image mask、90% attention mass 和谱能量设置；官方 dense SVD 需流式精确改造或单列近似版 | 主基线 |
| DataTailor | 信息量、独特性、代表性结合；逐样本谱熵与域内聚类 | 否 | 可迁移，但官方 Ward/距离矩阵有 O(n²) 开销、任务边界写死；长代码 SVD 也需评估。精确版资源不满足时使用明确标注的 DataTailor-approx，补小规模忠实对照 | 首轮条件基线 |
| Self-Filter-CLIP | CLIP 图文特征，score-net 与目标 VLM 联合训练；难度与近邻多样性选择 | 是 | 采用论文正式 CLIP 分支，避免新增外部评分 API；接入 code loss，训练 selector 后重置到统一基座训练最终子集。CLIP 文本窗口限制明确披露 | 首轮训练型基线 |

依据：[PRISM v5](https://arxiv.org/html/2502.12119v5)、[ScalSelect 官方实现](https://github.com/ChangtiWu/ScalSelect)、[DataTailor 官方实现](https://github.com/Yuqifan1117/DataTailor)、[Self-Filter 正式论文](https://aclanthology.org/2024.findings-acl.246/)及[CLIP 分支实现](https://github.com/RayRuiboChen/Self-Filter)。

PRISM 论文按 v5 固定，venue 元数据存在冲突，计划不以未确认的会议标签作前提。Self-Filter 的准确发表位置是 Findings of ACL 2024。

实现忠实性：PRISM 校验 visual-only 特征层和居中方式。ScalSelect 锁定官方预处理，利用分块 Gram/eigendecomposition 等精确等价实现前须在可承受子集核验谱与排名；randomized SVD 列为 approx。DataTailor 不把随机分片、KMeans 或 ANN 版本称原算法，近似版与精确版记录分数相关性、选择重合及端到端误差。

### 6.2 截图中其他方法

| 方法 | 如何用于 image→code | 计划层级 |
|---|---|---|
| Random | 相同分层预算，随机无放回 | 必须 |
| Length | assistant 监督代码 token 长度，默认长优先；instruction 长度作为诊断，避免模板长度没有区分力 | 首轮；明确为代码场景适配 |
| Perplexity | 统一冻结模型下、仅 assistant token 的平均 NLL；默认高 NLL 优先，记录长度与噪声偏置 | 首轮；方向预注册 |
| EL2N | 生成任务的 token 概率误差，按监督 token 归一；不能直接照搬分类样本公式 | 扩展；需核实原论文在 VLM 的具体适配 |
| GraNd | 固定参数集合和 warm-up 时点的逐样本梯度范数，控制长度 | 扩展；反向传播成本计入选择 |
| TIVE | 任务与样本影响；需 warm-up、梯度特征和任务元数据 | 扩展；成本可能接近完整训练 |
| COINCIDE | 小 VLM 特征聚类，按密度及可迁移性选择 | 推荐后续补充的聚类基线；披露代理模型 |
| ICONS | 多任务影响一致性；需要独立开发参考任务和梯度特征 | 扩展；不能用测试集计算影响 |
| InstructionGPT-4 | 外部评分、训练 selector 和多子集训练标签 | 可研究但不列第一轮：原方案小规模且成本高，代码场景需要重建标签体系 |

来源：[TIVE](https://github.com/simplelifetime/TIVE)、[COINCIDE](https://github.com/G-JWLee/COINCIDE_code)、[ICONS](https://github.com/princetonvisualai/icons)、[InstructionGPT-4](https://github.com/waltonfuture/InstructionGPT-4)、[GraNd/EL2N 原论文](https://arxiv.org/abs/2107.07075)。

这些方法不都属于 training-free，也不都能零改动使用。第一轮包含指定的四篇及廉价对照；扩展方法在基础结果和端到端开销明确后再进入执行清单。

截图里的数值是理解型 benchmark 上的原论文结果，不能搬到代码生成任务。我们的每个 baseline 均需重新选数、训练和评测。各方法预算分母、缺失评测列和原论文比例未必相同，不沿用截图 Rel.(%) 排名。

## 7. 主实验矩阵：先 10%

### 7.1 必须完成的 2×2 focus 对照

| 排名方向 | 全 decoder 层 0–35 | 中间 decoder 层 12–24 |
|---|---|---|
| top 10% | Visible-Focus-Top-All | Visible-Focus-Top-Mid |
| bottom 10% | Visible-Focus-Bottom-All | **Visible-Focus-Bottom-Mid：重点方法** |

这里的“10%”是样本预算，区域 top10% 是 focus 公式中的面积参数，两者分别记录。

主对比预注册：

- Bottom-Mid vs Random：是否存在选择收益。
- Bottom-Mid vs Bottom-All：同方向下中层的增益。
- Bottom-Mid vs Top-Mid：同层集合下方向的增益。
- 2×2 的方向 × 层集合交互：中层收益是否依赖 top/bottom。
- Bottom-Mid vs PRISM/ScalSelect：相同预算下是否有竞争力。

### 7.2 每个来源的第一轮清单

| 分组 | 训练条件数 | 内容 |
|---|---:|---|
| 不微调参考 | 0 | 同一个 Qwen3-VL-8B-Instruct |
| 全量参考 | 1 | 100% Full-Data LoRA，和子集方法使用相同 LoRA 协议 |
| 简单对照 | 3 | Random、Code-Length、Perplexity |
| 公开方法 | 4 | PRISM-Controlled、ScalSelect-Controlled、Self-Filter-CLIP-Controlled、DataTailor-Controlled（近似时标 DataTailor-approx-Controlled） |
| 本方法与消融 | 4 | 上述完整 2×2 |
| 合计 | 12 | 11 个 10% 子集 + 1 个 100% 参考 |

两套来源首轮 seed=42，总计最多 **24 次最终 SFT**；另计 Self-Filter 的 selector 联合训练以及必要的适配验证。DataTailor 条件不满足时该格标“待实现/资源受限”，不补造结果，其余实验继续。

Controlled 表示固定 task/modality/支持状态预算及共同随机支路。即使评分与数值计算忠实保留，预算分配仍是代码场景中的受控适配，不称完整原生复现。本文其他表格出现方法简称时默认指这一受控版本。

“全量参考”是数据量 100%，不是把 LoRA 改为全参数。当前仓库的 150k 模型和官方已训练模型都不能代替本轮两个来源各自的 100% 参考。

### 7.3 分布控制与成本控制

主表固定 task/modality/支持状态预算，采用同一四舍五入/最大余数规则保证总数严格等于 B。比较前后展示 domain、来源、答案长度、图片 token、元素数和可渲染率分布。代码长度分桶匹配先做统计诊断，不额外增加首轮 SFT，避免 bottom 收益只是短代码更多。

不同方法本来会改变 domain 配比。首轮额外输出自由配比的选样分布，不训练这些诊断子集。后续 P6 可选 Random、PRISM、ScalSelect、Bottom-Mid 做“仅取消可评分支路内 domain 配额”的训练诊断，支持状态配额与共同支路保持固定；若执行将另增最多 8 次 SFT。这仍是受控变体。完全原生版本需另列条件，支持占比也变化时不能把效果单独归因为 domain 配比。不能把改写过预算分配的 TIVE/COINCIDE/DataTailor 称完全原生复现。

等样本数为主协议。监督 token、图像 token、优化步数、实际训练时间另报；必要时增加等 token/等 GPU-hour 诊断，不宣称这些条件天然同时相等。

## 8. “整体指标与细粒度指标是否在不同层”的实验

### 8.1 指标定义

CLIP 衡量整图相似度，BLEU/TreeBLEU 衡量生成代码的词汇/结构匹配；它们不直接等价于“大尺度视觉能力”。文字、颜色、布局等拆项在相同输出上独立评测。

| 任务 | 整体/结构指标 | 细粒度指标 |
|---|---|---|
| Chart | CLIP、BLEU、TreeBLEU、执行/渲染成功率 | 文本 P/R/F1、数字/标题/图例正确率、文字位置、图形颜色、图表类型、子图布局、axes/目标 ROI 坐标 |
| Web | CLIP、HTML 结构相似度、渲染成功率 | block-match、文本、position、文字颜色；按钮/背景色另用 ROI 色差 |
| SVG | CLIP、有效 SVG/渲染率 | Tag F1、元素数量误差、形状/颜色/位置；不以几乎恒零的旧 TreeBLEU 作主指标 |
| LaTeX/TikZ | CLIP、编译率、TreeBLEU | Cmd F1、文字/符号、绘图元素位置 |
| 编辑/动画/其他 | 相应官方任务指标、执行率 | 编辑目标属性、未要求部分保持率；时序/交互指标单列 |

复用 ChartMimic 和 Design2Code 现有评测器，但需纠正语义：ChartMimic layout 主要是子图结构，默认 text 不含精确位置；Design2Code color 主要是文字颜色，不能拿来代替按钮背景色。

### 8.2 观察性分析

在固定开发/内部测试上分别计算每层对 text、shape、color、layout 的可见区域注意力，与对应细粒度指标及整体指标做相关性分析。控制来源、任务、输入分辨率、图像 token、代码长度、元素数和基础难度。输出层 × 指标热图、层带曲线、bootstrap 置信区间；对多层/多指标比较做校正。

可复用已有 VFL、分层 attention 与 logit-lens 框架。观察性曲线只能说明关联，不能凭某层 attention 高就写“这一层负责文本”。

### 8.3 成对图与因果干预

先在 chart/web 构造可验证的 clean/counterfactual 配对：chart 分文字、颜色、位置/布局、图表类型四类；web 分文字、颜色、位置/布局三类。每个任务适用属性计划至少 50 对，共至少 350 对；来源均衡，开发/测试按生成模板或原始项目分组。每对保持尺寸、网格、prompt 一致，对编辑区域和非编辑区域分别标注；不为 web 强凑“图表类型”干预。

在同一对上同时计算整体指标和所有适用细节指标，不通过“不同干预配不同指标”的设计预先制造分层。机制分析的三层带预注册为 0–11、12–23、24–35，各 12 层；数据选择的 Mid 仍固定为 12–24 共 13 层，两个定义分别标明，不混称。

两级计算：

1. 全 36 层用 teacher forcing 计算正确属性与备选属性的序列 log-prob、属性 token 准确率及恢复效果。修正 causal shift，按真实字符 span→token offset 对齐，处理多 token 属性，不以“预测里出现过任意一个词”当成功。
2. 只在预注册 early/mid/late 带及开发集确定的少量代表层生成完整代码，再渲染，计算 CLIP/BLEU/TreeBLEU 和同一套细粒度指标。独立测试不重新挑层。

干预包括目标 ROI 的视觉 hidden-state patch、完整视觉 token patch；加入 self-swap、等面积非目标 ROI、随机 ROI 对照。主设计每次只在一个 decoder 层边界替换一次，再按 early/mid/late 汇总单层效应；不能用不同宽度层带的重复替换作直接比较。若扩展多层替换，固定层数/替换次数并单列。明确实际改的是 hidden state 还是 K/V，不能声称两者严格等价。

Qwen3-VL 前几个 decoder 层还有 deepstack 视觉注入。须同步处理或固定该路径，避免早层干预被原图特征重新覆盖；视觉塔层编号与 decoder 层分开标记。干预实现首先通过 clean→clean 无影响和完整输入视觉通路替换的控制检查。后者应与直接更换输入图一致；不要求任意中间层视觉替换复现 donor 全部输出，因为原图信息可能已进入文本 residual。

先在 base 开发，后在每来源的 Full-Data、Random-10%、Bottom-Mid-10% 重复关键分析。计算资源不足时先完成预注册层带的生成验证，teacher-forced 与真实生成结果分开报告。

判断“分层”以指标 × 层/层带的交互、效应大小和置信区间为依据，不只比较最大值出现在第几层。若峰值区间重合，则结论为未发现可靠分离；不能把同一层内不同表示方向简化成互不相干的功能区。

## 9. 训练、评测与统计统一协议

### 9.1 默认训练配置

| 项目 | 计划默认值 |
|---|---|
| Base | 固定 revision 的 Qwen3-VL-8B-Instruct |
| 框架 | ms-swift，固定本地 commit/依赖环境 |
| 训练方式 | LoRA r16/alpha32/dropout0.05，语言层 all-linear；明确冻结视觉塔与 aligner |
| 优化 | bf16、AdamW、lr=1e-4、cosine、weight_decay=0.1、相同梯度裁剪与 warm-up 规则 |
| 数据曝光 | 主实验 2 epochs；所有同预算臂使用相同协议 |
| 有效 batch | 16；按批准资源调整 micro-batch/gradient accumulation，保持全局值 |
| 序列与图像 | 建议总长度 8192、max_pixels=1048576 为校准起点，长样本单独 16384 bucket；以数据审计和资源校准冻结最终值 |
| 初轮 seed | 42 |
| 解码 | greedy/temperature=0，相同 max_new_tokens/停止词，记录截断率 |
| 选择 checkpoint | 默认最终完整训练 checkpoint；若用开发集选择，所有方法统一规则 |

不沿用 2048 长度后静默丢弃长代码的做法。超过支持长度的有效样本先尝试统一长序列桶，实在无法处理则共同标记并披露，不让各臂在训练时各自跳过。最终 max_length、像素预算和长度策略在看到测试结果之前冻结。

真实数据量、监督 tokens、跳过数（要求为 0 或事先共同声明）、steps、配置 hash、seed、选择 ID、模型与 tokenizer revision 全部保存。Selector 的额外训练与最终子集训练分开计费；最终子集模型从相同初始 base 开始。

### 9.2 评测协议

所有模型使用相同样本清单和输入预处理。主结果同时给出：

- 端到端可用结果：固定全测试分母，缺预测、生成失败、渲染失败计 0。
- 代码结构得分：代码可分析时单独保留 BLEU/TreeBLEU，并明确它是否要求可执行。
- 成功条件视觉/细节均值：只作辅助，明确样本数，配对时使用同一成功交集。
- 成功率、长度截断率、评测器失败和基础设施失败原因。

GT 本身无法评测的样本在冻结清单阶段统一处理；不能因某个模型结果不好才删。固定执行合同下的非法代码、依赖违规或可重复的模型代码超时属于模型失败，主表计 0。评测器 bug、磁盘满、进程被外部杀死等设施故障固定重试后仍未解决，应标待补算，不能计 0，也不能缩小分母形成正式结果。模型因设施故障缺预测也先补齐，不能混同生成失败。禁止用黑图/白图文件存在代表渲染成功。

主评测包括本地已具备的 ChartMimic、Design2Code及新的内部清洁测试。SVG/LaTeX与其他任务补相应指标。Janus 的 DTVBench、InteractScience 等需在批准后核对正式测试资产与运行依赖，再列为可用扩展；不承诺目前未取得的测试集已能复现。

### 9.3 统计协议

第一轮单 seed 结果标为探索性。优先将四个 focus 臂、Random、PRISM、ScalSelect、Full-Data 在两来源上补到 3 个训练 seed（42、2026、3407）。选择排名固定，Random 同时记录抽样 seed；补充 Random 重抽样用于区分样本选择随机性与训练随机性。

上述关键 8 个条件 × 2 来源 × 2 个新增 seed = 32 次额外最终 SFT；P3 首轮 24 次加 P4 复现合计目标为 **56 次最终 SFT**，selector 联合训练、资源校准和明确另列的扩展不包含在此数。Random 重抽样先作选样分布诊断，如追加训练单独记入扩展预算。

正式报告样本/来源组级 bootstrap、seed 间均值和标准差；配对显著性以样本 ID 对齐，渲染率用精确 McNemar。主对比做 Holm 校正，逐层探索做 FDR 校正。预先确定主指标与最小有意义差异，避免只挑显著的一项。

若要声称 10% 接近全量，预注册非劣效判据：各核心任务端到端主指标允许差值暂定 0.01（0–1 指标），渲染率允许差 2 个百分点，并报告差值置信区间；正式阈值在开发阶段结合测量噪声冻结。“p>0.05”不能当作等价证据。结构/视觉/细节有取舍时分别陈述。

## 10. 比例曲线与后续扩展

10% 完成后，固定公式/训练协议，优先对 Random、Bottom-Mid、PRISM、ScalSelect 扩展到 5%、20%、30%、40%。各来源每个比例仍从完整候选池选，不从既有 10% 子集加采。排序方法采用同一全池排名的嵌套前缀，Random 使用同一随机排列；若某算法本身预算相关则记录其非嵌套性质。

按公开原始计数计算的参考预算如下，正式值仍依 N：

| 比例 | Janus 原始 803,101 条 | Vinci 原始 1,507,981 条 |
|---|---:|---:|
| 5% | 40,155 | 75,399 |
| 10% | 80,310 | 150,798 |
| 20% | 160,620 | 301,596 |
| 30% | 240,930 | 452,394 |
| 40% | 321,240 | 603,192 |

输出性能–样本数、性能–监督 tokens、性能–端到端 GPU-hours 三组曲线。100% 参考使用同协议。比例扩展单 seed 首轮额外为 2 来源 × 4 方法 × 4 新比例 = 32 次 SFT，再对主结论相关点补 seed。

后续可做联合池、跨 backbone 迁移、COINCIDE/TIVE/ICONS 等扩展。官方 JanusCoderV-7B/8B 可以作为外部推理参考，但其基座和训练数据不同，不用于证明纯粹的数据选择收益；文本 JanusCoder 不能直接充当图像输入模型。[官方模型说明](https://github.com/InternLM/JanusCoder)。

## 11. 成本、存储与工程产物

本轮只读查询：机器列出 8 张约 48GiB RTX 4090；这不代表全部 GPU 已获分配。/storage 当时剩余约 408GB。正式排期按届时可用且允许使用的卡数执行，不按历史 watchdog 的 GPU 白名单启动。

不从旧 150k 训练时长直接承诺全量耗时。批准后校准 CPU 渲染、每种 selector 的吞吐、峰值显存和 SFT 速度，生成资源表。公式统一为：

```text
end_to_end_cost = 全量清理/渲染 + 特征/attention提取 + selector额外训练
                  + 排名/聚类 + 最终SFT + 统一评测

SFT steps ≈ ceil(2 * 实际训练样本数 / 全局batch)
预计GPU-hours = steps * 实测step秒数 * 使用卡数 / 3600
```

PRISM/ScalSelect/本方法均报告首次全池评分成本与多比例复用后的摊销成本，不能仅报告第二次几乎零成本的排序。CPU-hours、峰值内存、存储、外部模型成本另列。

为避免全池热图耗尽存储，使用流式读取、分片 embedding、逐样本原始 ID 和状态表；仅保留审核示例的高分辨率热图，全池保留 patch 级聚合、稀疏 mask/框、分层分数及可复现参数。两套池合计约 231 万条，4096维 fp16 单份向量约 18.9GB（十进制），还需考虑额外分支、临时缓存和多比例训练产物。

优先复用 Vinci 现有 Arrow，不再复制完整图像目录；Janus 避免同时保留多份原始/解码/导出全量。保存 LoRA adapters，临时合并模型按任务复用；不自动清理用户既有模型、日志或 checkpoint。剩余空间不足以完成计划时，报告实际所需空间与受影响阶段。

拟定新目录（批准后才建立实验实现与数据产物）：

```text
code/selection_v2/              # 统一适配、visible focus、selector、评测协议
data/manifests/{janus,vinci}/   # 固定revision、划分、模态/任务/支持状态
res/selection_v2/visibility/    # 审核图、可见性质量报告
res/selection_v2/scores/        # 各方法分片分数、状态、配置
res/selection_v2/subsets/       # 来源×方法×比例的不可变ID清单
res/selection_v2/runs/          # LoRA、配置、日志
res/selection_v2/metrics/       # 固定分母逐样本结果
res/selection_v2/layers/        # 成对图、干预、分层曲线
res/selection_v2/reports/       # 主表、成本表、比例曲线与结论
```

## 12. 执行顺序与验收交付

| 阶段 | 工作 | 交付与进入下一步的条件 |
|---|---|---|
| P0 | 数据/方法协议冻结、修正focus与评测实现 | 固定模型/数据revision、任务映射、预算、无图支路、测试清单；关键控制检查通过 |
| P1 | Janus接入与两池全量审计；可见区域实现 | 真实 N、去重/污染表、支持覆盖率、16–24重点示例和200例审核；可见性验收通过 |
| P2 | 小批资源校准与baseline忠实性检查 | 吞吐/空间/显存表、精确与approx标签、完整SFT配置；不以小批结果替代全量实验 |
| P3 | 全量评分、10%子集、两来源首轮SFT | 22个子集SFT+2个100%参考的目标矩阵，统一主表和完整成本表；受限格明确标状态 |
| P4 | 关键对照补seed，整体/细粒度分层验证 | 2×2交互、多seed对比、分层热图、控制干预、真实生成指标；不预设层分离 |
| P5 | 5/20/30/40%比例曲线 | 固定全池排名、32次扩展SFT的目标矩阵、性能/数据/成本曲线 |
| P6 | 条件扩展 | 联合池、其他baseline/骨干、动画与交互benchmark；依据已冻结问题选择扩展 |

首个有用交付是“区域是否选对”的可视化与审计；首个端到端结论来自两池 10% 的受控比较。P0–P2 的小批处理仅用于实现/资源校准，最终排名和训练预算始终来自完整池。

## 13. 本次建议批准的范围

建议批准 **P0–P4：两套全量候选池、可见区域focus修正与验收、10%主矩阵、关键多seed和分层验证**。P5比例扩展和P6列为完整路线图，在10%成本/效果出来后再明确启动范围，避免一次铺开所有比例。

默认选择为：统一 Qwen3-VL 基座；两个来源分别训练；完整2×2包含 Bottom-Mid；固定任务/模态预算；无图和不支持部分采用共同支路；主query为位于全部输入图之后的完整prefill末有效token；可见性只改变评分区域、不直接删训练代码；Full-Data参考仍用同一LoRA协议；Self-Filter采用无需API的CLIP正式分支；公开方法标Controlled，DataTailor近似版如需使用会另加approx标注。

用户批准前，本文件属于可审阅方案，不触发上述执行。

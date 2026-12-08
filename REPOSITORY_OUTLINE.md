# Data-Select 仓库大纲（草案）

目标仓库为 [Fred-Zi/Data-Select](https://github.com/Fred-Zi/Data-Select)。读者应能在默认分支复现主实验，也能切到单一 baseline，下载已发布的选样清单，直接重建相应训练子集。以下路径布局和 Release 名称是规划，本文件列出的本机来源用于首次整理。

## 1. 主实验和分支

按已有训练清单和 VinciCoder Table 3，暂定主方法为 **Visible-Focus（L17–20）**。main 包含冻结候选池、区域可见性与注意力提取、分任务配额、Top/Bottom、Random 10% 对照、SFT 和五域评测。VinciCoder 主实验冻结池有 1,328,840 条，Top 和 Bottom 各选 132,884 条，其中 78,460 条重合。保留可评分样本的选取逻辑以及不可评分样本的共同配额，才能复现这两个集合。Full 和官方模型参照分别标出数据来源及训练协议。

| 拟定分支 | 内容 | 本机整理来源 |
|---|---|---|
| main | Visible-Focus、训练对照、公共评测与所有结果索引 | code/selection_v2、data/manifests/training_focus_mid17_20_20261113、res/selection_v2 |
| baseline/prism | PRISM v5，同支维护 10%/20%/30%、单阶段与顺序 SFT、1 epoch 与选点配置 | code/PRISM_Data_Selection、prism_epoch1_*、prism_top20_*、prism_top30_*、prism_transfer_*、prism_vinci_to_janus_*、prism_eval_* |
| baseline/scalselect | ScalSelect 选样、训练、评测 | scalselect_autodl_results，正式运行入口在 full/ |
| baseline/datatailor | DataTailor，标出特征、配额与训练所用实现 | datatailor_autodl，含 local4090/ 和 production/ |
| baseline/self-filter | Self-Filter，保留分池与合并运行配置 | self_filter_autodl，含 combined/ 与 benchmark_epoch1_rerun_20261130/ |
| baseline/coincide | COINCIDE 的参考特征、选样与 SFT | coincide_autodl |
| baseline/tive | TIVE 方法、配置与结果索引 | tive_autodl |
| baseline/icons | ICONS 方法、配置与结果索引 | icons_autodl |
| baseline/perplexity | 按困惑度进行数据选择的独立基线 | perplexity_autodl |

“代码和图对应”进入 main 的区域与 token 分析；“困惑度计算”进入 main 的 Focus 分组诊断。“一个epoch测试”归入对应 PRISM 训练配置；“查找论文最佳数据筛选比例”归入实验设计笔记，保留文献依据；“跑通四种数据选择基线”的小规模验证按方法落入各分支。早期探索以实验索引关联其脚本、配置、报告和产物版本，标明与正式表格的对应关系。

## 2. 各分支使用同一目录约定

| 位置 | 读者可以找到什么 |
|---|---|
| README.md | 方法、适用数据、环境安装、直接重建已选子集的命令、从头评分的命令 |
| src/、scripts/ | 样本定位、选择、训练、评测；各分支提供自己的默认配置和入口 |
| configs/ | 数据版本与候选池、分数和并列处理、选样预算、模型、训练与评测参数 |
| envs/ | 实际运行的 Python、PyTorch/CUDA、关键依赖锁、安装步骤；方法确实使用多套环境时按阶段拆分 |
| results/index.* | 方法、数据池、比例、阶段、发布版本、文件摘要及指标；main 汇总全项目 |
| analysis/、docs/ | 分组诊断、图文案例、筛选比例依据、五域评测协议和实验索引 |

先从共同提交分出各方法，使每个分支在干净检出后可独立使用。TIVE、ICONS 和 Perplexity 用到的既有候选池或划分应按版本重建或下载。将代码里指向其他方法工作目录的路径换成明确的输入参数。共享入口支持本地数据根目录、模型目录和输出目录；上游代码注明来源、版本、本项目改动及许可。发布时选取源代码、配置和依赖清单，排除原始数据、图片、训练样本正文、模型权重、虚拟环境、缓存、机器连接配置与凭据。

## 3. 筛选结果通过 GitHub Releases 发布

建议使用命名如 selections-v1 的版本标签，按“方法 × 候选池 × 比例或实验组”发布单独的压缩 JSONL 文件。main 和对应分支都索引固定版本的资产。每个版本配一个元数据文件和 SHA256SUMS。

- **样本坐标**。每条记录包含数据集标识、相对分片路径、从 0 开始的分片行号、原始 record_key。保持原清单顺序并记录该顺序的语义。有可靠记录时再附评分、排名或选入原因。训练时的打乱由配置中的 seed 和采样器重现。
- **清单元数据**。记录上游数据集 revision、候选池和 split 的定义及指纹、候选数 N、入选数 K、选样配置和代码版本。分别标识原始分片、冻结索引和发布文件的哈希。
- **导出**。Visible-Focus 使用 Top/Bottom 的 *_ids.npy 联结 global_v2 冻结 split.sqlite 的 samples 表取得源分片和行号；PRISM 使用其自身冻结 sample_index.npy；COINCIDE 的整数分片号用其 shards.json 解析。对使用重打包或本地派生分片的方法，须验证能映射回指定上游版本。
- **重建和验收**。提供 materialize_subset.py，从用户已有的对应版本数据按坐标提取。发布前对全部入选项检查坐标唯一性、分片和行号有效性、原清单有序 ID 哈希及 K；再用重建的子集跑一次训练数据加载检查。发现不一致时列明原因和受影响版本。
- **首批资产**。优先导出主实验 Top/Bottom、配套 Random 10% 和 PRISM 三档。已经定位到 DataTailor、Self-Filter、ScalSelect、COINCIDE 选样产物。TIVE、ICONS、Perplexity 的最终清单仍待核对，索引按“已定位 / 已验证 / 已发布”跟踪；筛选、训练、评测分别记状态。

PRISM 的三档计数可用来核对导出。以下分母来自该实验的冻结池。

| 冻结池 | 候选数 | 10% | 20% | 30% |
|---|---:|---:|---:|---:|
| VinciCoder | 1,368,230 | 136,823 | 273,646 | 410,469 |
| JanusCode 视觉训练池 | 260,924 | 26,092 | 52,185 | 78,277 |

## 4. 整理与上传顺序

1. 完成“历史任务 → 实际入口 → 配置与环境 → 选样产物 → 评测产物”的对照表，标出正式实验、小试、探索和未完成项。
2. 组装 main 和共享读写组件，先用一个小分片跑通安装、清单重建、数据加载与评测入口。
3. 从共同提交建各 baseline 分支，逐一还原其实际使用的环境，验证单独检出可获得全部输入。
4. 生成并校验各方法的选样 Release，以固定 tag 和 SHA-256 回填索引。将已验证的代码、配置和环境锁推送到对应分支。

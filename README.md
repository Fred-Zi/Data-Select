# 在新机器上用 TIVE 和 ICONS 筛选 VinciCoder

`migration/tive-icons` 随分支发布两种方法在 2026-12-12 约 23:00（北京时间）的断点。Git LFS 保存实际结果，13 个压缩包共 2.67 GiB，恢复后约 3.27 GiB。完整性清单逐文件记录 SHA-256。[断点清单](checkpoints/selection-state.json)

| 方法 | 预热与参照 | 已完成的候选特征或评分 | 最终选样预算 |
|---|---|---:|---:|
| TIVE | 158,226 条预热完成，保留 warm LoRA | 65,408 / 1,977,834（511 / 15,452 块） | 197,783 |
| ICONS | 85,857 条预热完成，保留 warm LoRA 与 5 组共 160 条参照梯度 | 132,224 / 1,717,148（1,033 / 13,416 块） | 171,715 |

上表记录原始混合池断点。**下载、校验、打分和导出默认使用 `--source vinci`，无需 JanusCode 原始数据。** 两种方法复用原混合池预热 LoRA。原归档的候选块都属于 Janus，Vinci 候选进度从 0 开始。保留各自原有的训练集划分和 ID，按原顺序每 128 条重新分块。新进度写在各自状态目录的 `vinci/` 下，旧结果保持不变。

| 方法 | Vinci 训练候选 | 新块数 | 10% 标签数 |
|---|---:|---:|---:|
| TIVE | 1,505,863 | 11,765 | 150,586 |
| ICONS | 1,321,593 | 10,325 | 132,159 |

TIVE 以本次首条 Vinci 梯度作为跨卡和续跑校验基准。新的纯 Vinci ICONS 任务会在目标机上重算并缓存 138 条 Vinci 参照向量，供所有卡和后续续跑共用。两套候选池不同，TIVE 在 Vinci 任务间分配配额，ICONS 在自己的 Vinci 训练池内计算投票阈值。若要继续原来的混合池任务，在下载、查看状态及运行命令中均加 `--source all`，沿用原输出路径。

## 1. 下载断点

在有 Git LFS 的 Linux 机器上执行。选择用于写入新进度的目录，恢复操作需要 Python 3.11 或以上。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch migration/tive-icons --single-branch https://github.com/Fred-Zi/Data-Select.git
cd Data-Select
git lfs pull --include='checkpoints/**'
STATE="$PWD/work/selection"
python3 scripts/migrate_selection_state.py restore --state-root "$STATE"
```

已有完整 clone 时先执行 `git fetch origin && git switch migration/tive-icons && git pull --ff-only`，再从 `git lfs pull` 开始。只跑一种方法时，可使用 `git lfs pull --include='checkpoints/icons/**'` 和 `restore --state-root "$STATE" --methods icons`，TIVE 同理。恢复脚本核验归档里的实际文件，并保留在新机器上已经算出的额外块。

## 2. 准备选样环境和公开输入

选样沿用历史运行的 Python 3.12、PyTorch 2.5.1+cu124、Transformers 4.57.3 和 fast_jl 0.1.3。使用装有 CUDA 12.4 Toolkit（含 nvcc）、兼容 C++ 编译器和 BF16 GPU 的节点。安装脚本编译当前环境所需的 CUDA 扩展。ICONS 通过 traker 0.3.2 调用投影器，TIVE 直接调用同一版本的 fast_jl CUDA 算子。两种方法各自的完整历史环境清单保存在对应实验目录。[TRAK 的编译环境说明](https://trak.readthedocs.io/en/latest/install.html)

```bash
python3.12 -m venv .venv-select
source .venv-select/bin/activate
bash scripts/setup_selection_env.sh

STATE="$PWD/work/selection"
DATA="$PWD/work/data"
MODEL="$PWD/work/models/Qwen3-VL-8B-Instruct"
python scripts/fetch_selection_inputs.py --data-root "$DATA" --model-dir "$MODEL"
```

默认下载 15 个 Vinci Parquet 分片（约 69.88 GiB）和固定版基座（约 16.34 GiB），已有文件会复用并校验。已有数据可将 `DATA` 设为包含 `VinciCoder-1.6M-SFT/` 的父目录、直接包含 Parquet 的目录、HF 的 `hub`、`datasets--DocTron-Hub--VinciCoder-1.6M-SFT` 或对应的 snapshot 目录。使用 `--verify-only` 可离线检查。首次逐片构建 SQLite 缓存可能需要较长时间。两种方法默认共用 `$DATA/.selection-cache`，可以通过 `export DATA_SELECT_CACHE_DIR="$PWD/work/selection-cache"` 指向空间充裕的目录。TIVE 的 Vinci 梯度另需约 46 GiB。

## 3. 单机多卡继续评分

以下示例用四张卡跑一种方法。将 `METHOD` 改成 `icons` 即可运行另一种。若调度器已设置 `CUDA_VISIBLE_DEVICES`，请保留它的分配。

```bash
METHOD=tive
python "experiments/$METHOD/run_local.py" --state-dir "$STATE/$METHOD" --status

CUDA_VISIBLE_DEVICES=0,1,2,3 python -u "experiments/$METHOD/run_local.py" \
  --state-dir "$STATE/$METHOD" --data-root "$DATA" --model-dir "$MODEL" \
  --num-gpus 4 --batch-size 2
```

**每卡 batch** 默认为 1，沿用原单样本路径。`--batch-size 2` 让四张卡各自同时处理两条样本。也可按可见设备顺序设置 `--batch-size 2,2,4,4`。批量模式对齐文本长度，合并视觉输入，每条样本按自己的答案长度计算损失并保留独立 LoRA 梯度，逐条执行原投影。动态补齐和 BF16 舍入可能影响分数。多样本批次发生 CUDA OOM 时，当前块会减半重试，单条仍溢出则报错。校验样本始终单条计算，历史 final/dev 沿用原设置。

**进度条** 由主进程汇总各卡已写入的样本，显示全池进度、速度和剩余时间。包括上次完成的块和未完成块中已写入的完整行。首次加载权重、建立缓存和校验梯度时，计数暂时不变。`--max-blocks` 限制本次新处理的块数，进度分母仍为全池。批处理作业可用 `--no-progress` 改为每块打印一次。中断后可更改 batch 或卡数。

首次可在末尾加 `--max-blocks 4`，最多新增 4 块。每个进程在一张卡上载入完整的基座和对应的预热 LoRA，从不同缺失块开始。每张卡先用对应的 Vinci 样本核验投影一致性。重启时使用同一个方法的 `--state-dir`，完整块会跳过，中断块从已写入的样本继续，卡数可以变化。两种方法也可以分别设置 `CUDA_VISIBLE_DEVICES=0,1` 和 `CUDA_VISIBLE_DEVICES=2,3`，各用 `--num-gpus 2` 同时运行。

## 4. 取出标签并训练

选择结束后标签及其校验元数据位于 `$STATE/tive/vinci/selection-labels/tive.tsv.gz` 或 `$STATE/icons/vinci/selection-labels/icons.tsv.gz` 及旁边的 `metadata.json`。可继续使用对应实验的原始训练配置；方法细节和验证步骤见 [TIVE 指南](experiments/tive/README.md) 和 [ICONS 指南](experiments/icons/README.md)。

要使用本仓库通用的单机四卡 SFT 入口，在**单独的训练环境**中安装 `envs/train.txt`，然后执行以下命令。此入口使用 ms-swift 的训练器配置，示例训练一轮，有效 batch 为 16。

```bash
METHOD=tive
python scripts/prepare_subset.py --labels "$STATE/$METHOD/vinci/selection-labels/$METHOD.tsv.gz" \
  --raw-dir "$DATA" \
  --output-dir "$STATE/prepared-vinci-$METHOD" --local-only
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash scripts/train_sft.sh \
  --dataset "$STATE/prepared-vinci-$METHOD/train.jsonl" --model-dir "$MODEL" \
  --output-dir "runs/vinci-$METHOD-selected" --batch-size 1 --grad-accum 4
```

## Data-Select 通用选样标签

用已有选样结果训练 Qwen3-VL。选一份标签清单，脚本就会从固定版本的 JanusCode 或 VinciCoder 下载涉及的 Parquet 分片，按清单顺序还原图文或纯文本对话，并启动语言侧 LoRA SFT。仓库随代码提供 15 份压缩标签，训练样本和权重由使用者下载。

## 从一份标签开始训练

在仓库根目录操作。训练环境使用 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU，以及与 PyTorch 构建兼容的驱动。参考环境使用 CUDA 13.0 版 PyTorch。只准备数据时，可以把安装命令中的依赖文件换成 `envs/prepare.txt`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/train.txt

# VinciCoder 主实验，训练 Visible-Focus Top 10% 的 132,884 条样本
CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh \
  --labels selection-labels/main/vinci_focus_top_mid17_20.tsv.gz \
  --prepared-dir work/focus-top --output-dir runs/focus-top
```

换成 DataTailor 时使用下面的命令。这份清单已经按原顺序混合两种数据源，共 192,604 条。两张卡各处理一个微批，累积 8 次，对应有效 batch 16。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/train_sft.sh \
  --labels selection-labels/baselines/datatailor.tsv.gz \
  --prepared-dir work/datatailor --output-dir runs/datatailor \
  --batch-size 1 --grad-accum 8
```

小试的步数上限须在一轮以内。首次验证可加 `--limit 2 --max-steps 1 --grad-accum 1`，并为小试使用单独的目录。只想查看命令可加 `--print-command`。即使只取两条，也需要下载它们所在的整个分片；完整清单可能涉及大部分源数据。磁盘还需容纳解出的图片和准备期间的临时排序文件。

## 只准备数据或复用已有子集

```bash
python scripts/prepare_subset.py \
  --labels selection-labels/prism/JanusCode-top20.tsv.gz \
  --output-dir work/prism-janus20 --cache-dir /data/hf/hub

bash scripts/train_sft.sh \
  --dataset work/prism-janus20/train.jsonl --output-dir runs/prism-janus20
```

缓存命中固定 revision 时，准备步骤支持 `--local-only`。训练机只有本地权重时，给训练命令加 `--local-only --model-dir /path/to/Qwen3-VL-8B-Instruct`。模型的默认下载版本为 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。所有主实验和 baseline 的正式 SFT 都固定为每份训练集 1 个 epoch。混合两种来源的清单整体训练一轮；顺序训练时，每阶段对该阶段的数据训练一轮。通用入口的默认学习率为 1e-4、上下文上限 32,768、LoRA rank 16、alpha 32、单卡微批 1、梯度累积 16，仅监督最后一轮回答。各方法的历史训练设置在其分支的 experiments/ 中；跨方法共用这套 SFT 默认值时应记录为一次新运行。

准备目录完成后包含 `train.jsonl`、`images/` 和 `prepared.json`。最后一个文件记录标签摘要、实际样本数、涉及的分片与 revision，以及训练 JSONL 的 SHA-256。每份清单使用独立目录。JSONL 中的图像路径为绝对路径，复用时保留目录位置。训练结果写入指定的新目录，其中包括 adapter checkpoint 和训练日志。

## 可用方法

| 分支 | 标签文件（相对 selection-labels/） | 数据源和规模 |
|---|---|---|
| main | main/vinci_focus_top_mid17_20.tsv.gz、main/vinci_focus_bottom_mid17_20.tsv.gz | VinciCoder，各 132,884 |
| main | main/janus_random10.tsv.gz、main/vinci_random10.tsv.gz | JanusCode 70,111；VinciCoder 132,884 |
| baseline/prism | prism/{JanusCode,VinciCoder}-top{10,20,30}.tsv.gz | 每个来源各三档，每次传入一个实际文件名 |
| baseline/datatailor | baselines/datatailor.tsv.gz | 混合来源 192,604 |
| baseline/self-filter | baselines/self-filter.tsv.gz | 混合来源 197,783 |
| baseline/coincide | baselines/coincide.tsv.gz | 混合来源 197,783 |
| baseline/scalselect | baselines/scalselect-janus.tsv.gz、baselines/scalselect-vinci.tsv.gz | JanusCode 44,292；VinciCoder 138,010 |
| baseline/tive、baseline/icons、baseline/perplexity | 正式清单待取得 | 可查看已有选样实现和配置 |

有正式清单的分支支持默认选样。例如切换到 DataTailor 后可直接运行以下命令。main 默认 Focus Top，PRISM 默认 VinciCoder 10%，ScalSelect 默认 VinciCoder；传入显式清单可选择其他来源或比例。

```bash
git switch baseline/datatailor
bash scripts/train_sft.sh --prepared-dir work/dt --output-dir runs/dt
```

各分支保留共同训练入口。用 `git switch baseline/prism` 等命令切换研究代码。main 的 experiments/ 收录 Focus、图文区域分析、困惑度诊断和 Table 3 评测，baseline 分支的 experiments/ 收录各自的实验代码与配置。这些历史程序沿用运行时文件布局和冻结的中间产物；从公开数据直接训练使用上面的 scripts/ 入口。各方法候选池的分母与 ID 编码有差异，跨方法比较用“数据集仓库、revision、公开分片、分片内行号”匹配。字段和校验方式见 [标签说明](selection-labels/README.md)。

数据集版本分别固定为 [JanusCode-800K](https://huggingface.co/datasets/QiushiSun/JanusCode-800K/tree/85d0a762853d98ddeca92e2de64189063809c010) 和 [VinciCoder-1.6M-SFT](https://huggingface.co/datasets/DocTron-Hub/VinciCoder-1.6M-SFT/tree/974a038fb6f695e7a935112d4df430926fc468b3)。

## 在 Codex 中使用

打开本仓库，调用 `$train-selected-data`，例如“用 PRISM 的 JanusCode 20% 标签，只重建前两条到 work/prism-check”。若需要训练，可说明数据清单、显卡和输出目录。详见 [skill](.agents/skills/train-selected-data/SKILL.md)。

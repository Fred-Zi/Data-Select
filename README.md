# Data-Select

用已有选样结果训练 Qwen3-VL。准备脚本读取固定版本的 JanusCode 或 VinciCoder 原始数据，按标签清单还原图文或纯文本对话。训练脚本用这些样本启动语言侧 LoRA SFT。仓库随代码提供 17 份压缩标签，支持使用本地原始 Parquet 或从 Hugging Face 获取分片。

## PRISM Top 40%

本分支包含 VinciCoder 547,292 条和视觉 JanusCode 104,370 条入选标签。把下面的 `TRAIN_SOURCE` 设为 `vinci` 或 `janus`，即可从 Qwen3-VL 基座单独训练该来源一轮。默认值 `both` 先训 VinciCoder 一轮，再加载其 LoRA 训练 JanusCode 一轮。把 `/path/to/raw` 换成原始 Parquet 所在目录。四卡示例的有效 batch 为 4 × 8 × 2 = 64。

```bash
TRAIN_SOURCE=both
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 python scripts/train_prism40.py \
  --train-source "$TRAIN_SOURCE" \
  --raw-dir /path/to/raw \
  --prepared-dir work/prism40-local-b2-a8/prepared \
  --work-dir "work/prism40-${TRAIN_SOURCE}-b8-a2" \
  --batch-size 8 --grad-accum 2
```

脚本只准备选中的来源。若对应数据都已在 `--prepared-dir` 中，可以省略 `--raw-dir`。例如选 `both` 时，已有完整的 `VinciCoder/`、只缺 `JanusCode/`，可直接传 JanusCode 原始目录。如果两份都要准备，传它们的共同父目录，或为两个原始目录各传一次 `--raw-dir`。训练顺序文件、日志和 checkpoint 写入 `--work-dir`。目录结构、离线训练和恢复命令见 [PRISM 40% 训练指南](experiments/prism/top40/README.md)。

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
| baseline/prism | prism/{JanusCode,VinciCoder}-top{10,20,30,40}.tsv.gz | 每个来源各四档，每次传入一个实际文件名 |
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

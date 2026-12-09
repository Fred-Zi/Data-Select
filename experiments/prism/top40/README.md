# 训练 PRISM Top 40%

在 `baseline/prism` 分支运行 `scripts/train_prism40.py`。程序先从固定的 Qwen3-VL-8B-Instruct 基座在 VinciCoder 上训练一轮，再加载该轮末的 LoRA 权重，在视觉 JanusCode 上训练一轮。第二阶段重新初始化 AdamW 和学习率调度器。完整的 40% 清单已经随分支提供。

下表给出有效 batch 为 16 时的全量训练规模。

| 阶段 | 冻结训练池 | 入选样本 | 有效 batch | 更新数 | 末批补入 |
|---|---:|---:|---:|---:|---:|
| VinciCoder | 1,368,230 | 547,292 | 16 | 34,206 | 4 |
| JanusCode（有图） | 260,924 | 104,370 | 16 | 6,524 | 14 |

## 环境与启动

在训练机上的普通 Git 检出目录执行以下命令。使用 Linux、Python 3.12 和支持 BF16 的 NVIDIA GPU。可复用项目已有的 ms-swift 环境；新环境按 [依赖清单](../../../envs/train.txt) 安装。

```bash
git switch baseline/prism
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/train.txt
```

### 用本地数据一次启动两个阶段

把 `RAW_DIR` 换成原始 Parquet 的实际位置。下面的例子复用已有的准备目录，训练结果写到本次运行的 `work/prism40-run2`。

```bash
RAW_DIR="/path/to/raw"
PREPARED_DIR="work/prism40-local-b2-a8/prepared"
WORK_DIR="work/prism40-run2"
BATCH_SIZE=8
GRAD_ACCUM=2

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 python scripts/train_prism40.py \
  --raw-dir "$RAW_DIR" --prepared-dir "$PREPARED_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM"
```

| 目录 | 内容和用途 |
|---|---|
| `--raw-dir` | 已下载的原始 Parquet。两个数据集在同一目录下时，可传含 `VinciCoder-1.6M-SFT/` 和 `JanusCode-800K/` 的父目录。也支持子目录名 `VinciCoder/` 和 `JanusCode/`。 |
| `--prepared-dir`（旧名 `--data-dir`） | 按来源保存选出的 Top 40%。每个已准备的子目录含 `train.jsonl`、`prepared.json` 和 `images/`。JSONL 记录了图片的绝对路径，复用时须保持原图片路径可访问。 |
| `--work-dir` | 本次运行的训练顺序文件、训练日志和 checkpoint。不同 batch 设置可用各自的工作目录，共享同一个准备目录。 |

每个来源的准备目录为空或尚未创建时，脚本从本地分片提取该阶段的入选样本。有完整子目录时，校验并直接复用。例如只准备好了 VinciCoder，可以把 `--raw-dir` 直接指向 JanusCode 原始数据集。脚本先用现成的 VinciCoder 训练，再准备并训练 JanusCode。两套原始数据分别位于不同磁盘时，将示例中的 `--raw-dir "$RAW_DIR"` 换成 `--raw-dir /disk1/VinciCoder-1.6M-SFT --raw-dir /disk2/JanusCode-800K`。本地分片须保留标签所用固定版本的相对路径和行顺序。

两份子集都已准备好时，可以省略 `--raw-dir`，仅传 `--prepared-dir` 以只读方式复用。加 `--print-command` 可先预览。指定本地原始分片后，数据准备只读本地文件。如果基座模型也已下载，在命令末尾加 `--model-dir /path/to/Qwen3-VL-8B-Instruct --local-only` 即可完全离线。

**有效 batch = 训练进程数 × 每卡 batch size × 梯度累积步数。** 上例为 4 × 8 × 2 = 64。想在四卡上保持历史的有效 batch 16，可设置 `--batch-size 2 --grad-accum 2`。两个参数均为正整数。`--batch-size` 默认为 1。省略 `--grad-accum` 时，脚本取 `max(1, 16 // (进程数 × 每卡 batch size))`，其中 `//` 为向下取整。

每阶段更新数等于入选数除以有效 batch 后向上取整。末批从本轮洗牌后的开头取样补齐。例如单卡取 `--batch-size 2 --grad-accum 16` 时，有效 batch 为 32，VinciCoder 和 JanusCode 各更新 17,103 和 3,262 次，每个来源仍训练一轮。

### 单独准备数据和使用 Hub 缓存

若只想准备数据，可以单独运行准备脚本。以下命令用本地 Parquet 准备 JanusCode，目标目录应为空或尚未创建。

```bash
python scripts/prepare_subset.py \
  --labels selection-labels/prism/JanusCode-top40.tsv.gz \
  --raw-dir "$RAW_DIR" --output-dir "$PREPARED_DIR/JanusCode"
```

若只有标签，训练命令可以同时省略 `--raw-dir` 和 `--prepared-dir`。这会沿用原来的自动准备流程，结果写到 `$WORK_DIR/prepared/<来源>/`。可加 `--cache-dir /path/to/huggingface/hub` 指定 Hub 缓存，缺少的固定版本分片会从 Hub 下载。

### 多卡与小试

**双卡**示例使用每卡 2 条样本、累积 4 步，有效 batch 为 2 × 2 × 4 = 16。ms-swift 在同一台机器上启动 DDP，每张卡持有完整模型副本。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 python scripts/train_prism40.py \
  --raw-dir "$RAW_DIR" --prepared-dir "$PREPARED_DIR" \
  --work-dir work/prism40-2gpu-b2-a4 --batch-size 2 --grad-accum 4
```

**先做小试**可以使用每个来源的前 16 条，在单卡上以有效 batch 16 各更新一次。原始路径需包含两个来源，小试使用独立的准备目录和工作目录。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py \
  --raw-dir "$RAW_DIR" --prepared-dir work/prepared/prism40-first16 \
  --work-dir work/prism40-smoke --batch-size 1 --grad-accum 16 --limit 16
```

## 分阶段运行、恢复与产物

如需分别安排两次作业，下面的四卡命令沿用上文定义的变量。两阶段使用相同的模型、卡数、每卡 batch size 和梯度累积步数。第二条命令会校验 VinciCoder 轮末 adapter，再开始 JanusCode。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 python scripts/train_prism40.py \
  --raw-dir "$RAW_DIR" --prepared-dir "$PREPARED_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --stage vinci
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 python scripts/train_prism40.py \
  --raw-dir "$RAW_DIR" --prepared-dir "$PREPARED_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --stage janus
```

中断后用原来的参数加 `--resume`。改变每卡 batch size、梯度累积或卡数时使用新的 `--work-dir`。旧版脚本创建的运行按原来的每卡 1、有效 batch 16 继续。脚本校验并跳过已完成阶段，从当前阶段最近一个完整 checkpoint 恢复其模型、优化器、调度器和随机状态。首次 checkpoint 生成前发生中断时，保留已准备的数据，按报错提示将该阶段的 runs 子目录移到别处，再重新启动。默认每 500 步及训练结束时保存 checkpoint。

下表中的 B 表示实际有效 batch，S 表示该阶段的更新数。每阶段的 `<来源>.complete.json` 记录实际 checkpoint 路径。

| 工作目录内的文件 | 用途 |
|---|---|
| epochs/{VinciCoder,JanusCode}/epoch-seed42-b{B}.jsonl | 使用 `--prepared-dir` 时生成的训练顺序文件 |
| epochs/{VinciCoder,JanusCode}/epoch-seed42-b{B}.json | 对应 JSONL 的校验值、实际训练位置数和补齐数 |
| runs/VinciCoder/checkpoint-{S}/ | 第一阶段轮末 adapter 和完整训练状态 |
| runs/JanusCode/checkpoint-{S}/ | 全量 40% 实验最终 adapter 和完整训练状态 |
| VinciCoder.complete.json、JanusCode.complete.json | 完成步数、轮末 adapter 摘要、第二阶段父 adapter 摘要 |

## 和历史 20%、30% 的对照

使用同一份冻结 PRISM v5 冗余分数，按分数升序、样本键升序排序。每个来源从同一排名开头取四舍五入后的 40%。已逐行校验历史 10%、20%、30% 清单恰好是本次清单的前缀，并校验两个来源各自的 512 个冻结 dev 样本与选中训练样本无分组重叠。

训练使用 BF16、语言侧 LoRA r16/alpha32/dropout 0.05、32,768 上下文，冻结视觉塔与对齐层，只监督最后一轮回答。每阶段按历史 seed 42 洗牌，用当轮开头的样本补齐末批。AdamW 的 beta 为 (0.9, 0.999)，权重衰减 0.01，峰值学习率 1e-4。每阶段仅执行十轮余弦计划中的第一轮，warmup 为该阶段十轮总步数的 3%（向上取整）。有效 batch 为 16 时两阶段分别 warmup 10,262 和 1,958 步。改变有效 batch 后，脚本按新步数重新计算。

历史 20%/30% 使用自定义训练器。本脚本使用 ms-swift 的模板、损失归约、微批处理和 checkpoint 实现；数值结果可能不同。脚本完成后交付两阶段 adapter，历史 dev 评估和下游 benchmark 需单独运行。

有原始 PRISM 分数和冻结索引时，可用以下命令独立重导清单。常规训练直接使用仓库内两份标签。

```bash
python experiments/prism/top40/export_labels.py \
  --reference /path/to/prism_reference \
  --metadata selection-labels/prism/metadata.json \
  --output-dir work/check-top40-export
```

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

### 从准备好的数据启动

如果上一次用了 `--work-dir work/prism40`，且两个来源均已准备完毕，可直接使用下面的命令。其他位置只需修改 `DATA_DIR`。每个来源的子目录应包含 `train.jsonl`、`prepared.json` 和 `images/`。JSONL 记录了图片的绝对路径，训练机需要能从原路径访问图片。

```bash
BATCH_SIZE=2
GRAD_ACCUM=8
DATA_DIR="work/prism40/prepared"
WORK_DIR="work/prism40-1gpu-b${BATCH_SIZE}-a${GRAD_ACCUM}"

CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py \
  --data-dir "$DATA_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM"
```

`--data-dir`（别名 `--prepared-dir`）只读取已准备好的 PRISM Top 40% 样本并校验其摘要，跳过数据分片下载。脚本把每阶段的训练顺序文件和校验记录写入 `$WORK_DIR/epochs/<来源>/`。模型默认仍使用固定的 Hub 快照。已有本地权重时，可在命令末尾加 `--model-dir /path/to/Qwen3-VL-8B-Instruct --local-only` 离线训练。加 `--print-command` 可先预览。

**有效 batch = 训练进程数 × 每卡 batch size × 梯度累积步数。** 上例中的 `BATCH_SIZE=2` 表示每张卡一次处理 2 条样本，`GRAD_ACCUM=8` 表示累积 8 次再更新。显存紧张时可以改成 1 × 16。两个参数均为正整数。`--batch-size` 默认为 1。省略 `--grad-accum` 时，脚本取 `max(1, 16 // (进程数 × 每卡 batch size))`，其中 `//` 为向下取整。

每阶段更新数等于入选数除以有效 batch 后向上取整。末批从本轮洗牌后的开头取样补齐。例如单卡取 `--batch-size 2 --grad-accum 16` 时，有效 batch 为 32，VinciCoder 和 JanusCode 各更新 17,103 和 3,262 次，每个来源仍训练一轮。

### 首次从标签准备数据

若手头只有原始分片或标签，可以先单独运行准备脚本。选择容量充足的持久目录，命令依次准备两个来源。将 `CACHE_DIR` 指向已有的 Hugging Face Hub 缓存即可复用已下载的固定版本分片，缺少的分片会自动下载。全部已缓存时可在准备命令加 `--local-only`。准备结束后，将训练命令的 `DATA_DIR` 设为这里的目录。

```bash
DATA_DIR="work/prepared/prism40"
CACHE_DIR="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
python scripts/prepare_subset.py \
  --labels selection-labels/prism/VinciCoder-top40.tsv.gz \
  --output-dir "$DATA_DIR/VinciCoder" --cache-dir "$CACHE_DIR"
python scripts/prepare_subset.py \
  --labels selection-labels/prism/JanusCode-top40.tsv.gz \
  --output-dir "$DATA_DIR/JanusCode" --cache-dir "$CACHE_DIR"
```

也可以在训练命令中省略 `--data-dir`。此时脚本沿用原流程，在 `$WORK_DIR/prepared/<来源>/` 中复用或自动准备数据，并在同一目录生成训练顺序文件。可用 `--cache-dir` 指定下载分片的 Hub 缓存。

### 多卡与小试

**双卡**示例使用每卡 2 条样本、累积 4 步，有效 batch 为 2 × 2 × 4 = 16。ms-swift 在同一台机器上启动 DDP，每张卡持有完整模型副本。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 python scripts/train_prism40.py \
  --data-dir "$DATA_DIR" --work-dir work/prism40-2gpu-b2-a4 --batch-size 2 --grad-accum 4
```

**先做小试**可以使用每个来源的前 16 条，在单卡上以有效 batch 16 各更新一次。分片下载以整个 Parquet 文件为单位。小试和全量使用不同的工作目录。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py \
  --work-dir work/prism40-smoke --batch-size 1 --grad-accum 16 --limit 16
```

## 分阶段运行、恢复与产物

如需分别安排两次作业，下面的单卡命令沿用上文定义的变量。两阶段使用相同的模型、卡数、每卡 batch size 和梯度累积步数。第二条命令会校验 VinciCoder 轮末 adapter，再开始 JanusCode。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py --data-dir "$DATA_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --stage vinci
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py --data-dir "$DATA_DIR" --work-dir "$WORK_DIR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --stage janus
```

中断后用原来的参数加 `--resume`。改变每卡 batch size、梯度累积或卡数时使用新的 `--work-dir`。旧版脚本创建的运行按原来的每卡 1、有效 batch 16 继续。脚本校验并跳过已完成阶段，从当前阶段最近一个完整 checkpoint 恢复其模型、优化器、调度器和随机状态。首次 checkpoint 生成前发生中断时，保留已准备的数据，按报错提示将该阶段的 runs 子目录移到别处，再重新启动。默认每 500 步及训练结束时保存 checkpoint。

下表中的 B 表示实际有效 batch，S 表示该阶段的更新数。每阶段的 `<来源>.complete.json` 记录实际 checkpoint 路径。

| 工作目录内的文件 | 用途 |
|---|---|
| epochs/{VinciCoder,JanusCode}/epoch-seed42-b{B}.jsonl | 使用 `--data-dir` 时生成的训练顺序文件 |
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

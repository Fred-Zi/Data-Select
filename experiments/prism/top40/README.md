# 训练 PRISM Top 40%

在 `baseline/prism` 分支运行 `scripts/train_prism40.py`。程序先从固定的 Qwen3-VL-8B-Instruct 基座在 VinciCoder 上训练一轮，再加载该轮末的 LoRA 权重，在视觉 JanusCode 上训练一轮。第二阶段重新初始化 AdamW 和学习率调度器。完整的 40% 清单已经随分支提供。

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

python scripts/train_prism40.py --work-dir work/prism40 --print-command
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py --work-dir work/prism40
```

正式命令会校验标签 SHA-256，按标签中固定的 Hugging Face revision 下载需要的 Parquet 分片，再写出两个阶段的数据和 checkpoint。工作目录应放在容量充足的持久磁盘上，容纳数据缓存、解出的图片、清单原序及训练顺序两份 JSONL、排序临时文件和 checkpoint。缓存位置可用 `--cache-dir /data/hf/hub` 指定，默认基座也可换成已下载的同一快照，如 `--model-dir /path/to/Qwen3-VL-8B-Instruct`。当所需分片均已缓存时，搭配本地模型加 `--local-only` 即可离线运行。

**双卡**时由脚本按进程数调整梯度累积，保持有效 batch 16。下面的命令在单台机器使用两张卡，先启动一个 Python 进程，内部由 ms-swift 拉起 DDP。每张卡持有完整模型副本；32,768 token 长样本所需显存取决于所用 GPU 和训练环境。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 \
  python scripts/train_prism40.py --work-dir work/prism40-2gpu
```

**先做小试**可以把每个来源限制为前 16 条，两个阶段各做一次更新。分片下载以整个 Parquet 文件为单位。小试和全量使用不同的工作目录。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_prism40.py \
  --work-dir work/prism40-smoke --limit 16
```

## 分阶段运行、恢复与产物

如需分别安排两次作业，两条命令使用**相同的工作目录、模型和卡数**。第二条命令会校验 VinciCoder 轮末 adapter，再开始 JanusCode。

```bash
python scripts/train_prism40.py --work-dir work/prism40 --stage vinci
python scripts/train_prism40.py --work-dir work/prism40 --stage janus
```

中断后用原来的参数加 `--resume`。脚本校验并跳过已完成阶段，从当前阶段最近一个完整 checkpoint 恢复其模型、优化器、调度器和随机状态。首次 checkpoint 生成前发生中断时，保留已准备的数据，按报错提示将该阶段的 runs 子目录移到别处，再重新启动。默认每 500 步及训练结束时保存 checkpoint。

| 工作目录内的文件 | 用途 |
|---|---|
| prepared/{VinciCoder,JanusCode}/prepared.json | 标签哈希、样本数、公开分片与 revision |
| prepared/{VinciCoder,JanusCode}/epoch-seed42-b16.json | 训练顺序文件的校验值、实际训练位置数和补齐数 |
| runs/VinciCoder/checkpoint-34206/ | 第一阶段轮末 adapter 和完整训练状态 |
| runs/JanusCode/checkpoint-6524/ | 全量 40% 实验最终 adapter 和完整训练状态 |
| VinciCoder.complete.json、JanusCode.complete.json | 完成步数、轮末 adapter 摘要、第二阶段父 adapter 摘要 |

## 和历史 20%、30% 的对照

使用同一份冻结 PRISM v5 冗余分数，按分数升序、样本键升序排序。每个来源从同一排名开头取四舍五入后的 40%。已逐行校验历史 10%、20%、30% 清单恰好是本次清单的前缀，并校验两个来源各自的 512 个冻结 dev 样本与选中训练样本无分组重叠。

训练使用 BF16、语言侧 LoRA r16/alpha32/dropout 0.05、32,768 上下文，冻结视觉塔与对齐层，只监督最后一轮回答。每阶段按历史 seed 42 洗牌，用当轮开头的样本补齐末批。AdamW 的 beta 为 (0.9, 0.999)，权重衰减 0.01，峰值学习率 1e-4。每阶段仅执行十轮余弦计划中的第一轮，warmup 分别为 10,262 和 1,958 步。这些参数由两阶段入口自动设置。

历史 20%/30% 使用自定义训练器。本脚本使用 ms-swift 的模板、损失归约、微批处理和 checkpoint 实现；数值结果可能不同。脚本完成后交付两阶段 adapter，历史 dev 评估和下游 benchmark 需单独运行。

有原始 PRISM 分数和冻结索引时，可用以下命令独立重导清单。常规训练直接使用仓库内两份标签。

```bash
python experiments/prism/top40/export_labels.py \
  --reference /path/to/prism_reference \
  --metadata selection-labels/prism/metadata.json \
  --output-dir work/check-top40-export
```

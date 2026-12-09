---
name: train-selected-data
description: 在 Data-Select 仓库中从已发布的选样标签准备数据，或用一份已筛选的 train.jsonl 和指定的基座或 checkpoint 启动单轮 LoRA SFT。
---

在用户的 Data-Select 检出目录运行所需入口。用户提供已筛选数据目录时，直接进入 SFT 步骤。用户只要求准备数据或预览命令时，完成对应步骤即可。

## 按标签准备数据

按方法、来源和比例选择一份 `.tsv.gz`，保留同目录的 `metadata.json`。执行 `python scripts/prepare_subset.py --labels FILE --raw-dir RAW --output-dir NEW_DIR`。使用 Hub 缓存时可将原始目录参数换成 `--cache-dir DIR --local-only`。小试可加 `--limit N` 只取原顺序的前 N 项。准备完毕后用 `prepared.json` 的样本数和标签摘要确认子集。JSONL 中的图片路径为绝对路径，复用时保留图片位置。

## 用准备好的数据训练

执行 `bash scripts/train_sft.sh --data-dir DATA --model MODEL --output-dir NEW_RUN`。DATA 指向直接包含 `train.jsonl` 的目录。每次调用训练这份输入数据 1 个 epoch，数据目录的名称和来源均由用户决定。可用 `--print-command` 预览，按用户的 GPU 数配置 `NPROC_PER_NODE`、`--batch-size` 和 `--grad-accum`。

- 从基座或完整 checkpoint 开始时，将模型路径或兼容的 Hugging Face 基座模型 ID 传给 `--model`。
- 从已有 LoRA 权重开始时，将本地 adapter checkpoint 传给 `--model`。若基座路径有变化，显式传入 `--model BASE --init-adapter CKPT`。切换数据时使用新的 `--output-dir`。
- 继续同一次中断训练时，沿用数据、模型、batch 和输出目录，加 `--resume-from-checkpoint CKPT` 恢复训练状态。通过输出目录的 trainer 日志和 checkpoint 核对训练结果。

用户明确要求复现 PRISM Top 40% 固定协议时，使用 `scripts/train_prism40.py`。其 `--train-source vinci|janus|both` 决定研究实验的来源和阶段顺序。[Top 40% 指南](../../../experiments/prism/top40/README.md)

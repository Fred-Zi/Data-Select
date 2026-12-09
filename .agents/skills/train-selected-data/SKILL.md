---
name: train-selected-data
description: 在 Data-Select 仓库中，使用现成的 Visible-Focus、Random 或 baseline 入选标签，从固定版本 JanusCode 和 VinciCoder 重建子集，并按用户请求启动 Qwen3-VL LoRA SFT。也适用于离线缓存准备和复用已生成的 train.jsonl。
---

在含有 `scripts/prepare_subset.py`、`scripts/train_sft.sh` 和 `selection-labels/` 的仓库根目录工作。若 skill 安装在其他位置，用用户给定的 Data-Select 检出目录。环境安装和参数在仓库 README 中。

1. 按方法、数据源、比例选择一份 `.tsv.gz`，保留其同目录的 `metadata.json`。main 有 VinciCoder Focus Top、Bottom 和两源 Random；PRISM 有两个来源各四档；ScalSelect 按来源分文件；DataTailor、Self-Filter、COINCIDE 各自的文件已包含两种来源。遇到当前无正式清单的方法，报告缺少哪个产物。
2. 只需要训练数据时执行 `python scripts/prepare_subset.py --labels FILE --output-dir NEW_DIR`。解析器自动核验 SHA-256 和计数，按公开分片内行号获取源样本。指定 `--limit N` 只取原顺序的前 N 项；在报告中保留这个范围。已有固定版本 Hub 缓存时可用 `--cache-dir DIR --local-only`。
3. 运行 PRISM 40% 时，执行 `python scripts/train_prism40.py --train-source SOURCE --raw-dir RAW_ROOT --prepared-dir PREPARED_ROOT --work-dir RUN`。SOURCE 选 `vinci` 或 `janus` 时，从基座模型单独训练所选来源。选 `both`（默认）时，先训练 VinciCoder，再用其轮末 LoRA 初始化 JanusCode。脚本只检查所选来源的准备目录。已有子集直接复用，缺少的子集从原始 Parquet 按标签提取。所选来源均已准备好时可省略 `--raw-dir`。[Top 40% 指南](../../../experiments/prism/top40/README.md)
4. 用户要求从单份标签训练时，执行 `bash scripts/train_sft.sh --labels FILE --prepared-dir NEW_DIR --output-dir NEW_RUN`。使用分支默认标签可省略 --labels；默认文件记录在 configs/default-selection.txt。已准备子集则执行 `bash scripts/train_sft.sh --dataset DIR/train.jsonl --output-dir NEW_RUN`。离线训练附 `--model-dir LOCAL_MODEL --local-only`。按所选设备和总 batch 设置 GPU 数、每卡 batch 和梯度累积；跨方法比较时记录这些设置。
5. 正式 SFT 固定为每份训练集 1 个 epoch。混合清单整体一轮；顺序 SFT 每阶段一轮。小试的 --max-steps 应能在首轮完成。
6. 以 `prepared.json` 的 count、full_count、labels_sha256 确认使用的子集，以训练输出目录中的 trainer 日志和 adapter checkpoint 确认训练进度。将准备目录保留在原路径，JSONL 中的图片使用绝对路径。用户只要求写脚本、准备数据或预览命令时，分别完成对应阶段。

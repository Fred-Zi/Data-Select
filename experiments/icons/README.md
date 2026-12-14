# 在新机器上续跑 ICONS

默认使用 `--source vinci`。复用原混合池的预热 LoRA，在冻结的训练集内仅对 1,321,593 条 Vinci 候选进行评分。原 160 条参照中，按 chart、web、svg、plot、chem 顺序分别保留 25、17、32、32、32 条 Vinci 参照，逐组重算均值。无需读取 Janus 原始数据。加 `--source all` 则继续原 1,717,148 条混合候选的流程。每张卡载入同一份 Qwen3-VL-8B-Instruct 和预热 LoRA，计算每条样本最后一轮回答的平均交叉熵梯度，在 43,646,976 个 LoRA 参数上使用历史 TRAK Rademacher 投影（5,120 维，种子 0），保存五个任务的相似度。

## 安装

参考环境为 Linux x86_64、Python 3.12、BF16 CUDA GPU，原运行使用 A100 PCIe 40 GB。每卡各载入完整模型。下面以 CUDA 12.4 工具链为例，编译 fast_jl 需可用的 nvcc 和与 PyTorch 兼容的 CUDA 开发环境。请在目标 GPU 所在节点编译。fast_jl 与投影兼容性会在实际 GPU 上检查。

```bash
python3.12 -m venv .venv-icons
source .venv-icons/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r experiments/icons/requirements.txt
python -m pip install setuptools==80.9.0 wheel==0.43.0 ninja
python -m pip install --no-build-isolation fast_jl==0.1.3
```

## 运行

从仓库根目录运行。将 `STATE` 设为还原快照里的 `icons` 目录。`BASE` 指向完整的 Qwen/Qwen3-VL-8B-Instruct，固定 revision 为 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。`DATA` 是共享的输入目录；放置公开 Parquet 或原机镜像的方法见仓库根目录的迁移说明。

```bash
STATE=/path/to/state/icons
DATA=/path/to/data
BASE=/path/to/Qwen3-VL-8B-Instruct

python experiments/icons/run_local.py --state-dir "$STATE" --status

CUDA_VISIBLE_DEVICES=0,1,2,3 python -u experiments/icons/run_local.py \
  --state-dir "$STATE" --data-root "$DATA" --model-dir "$BASE" --num-gpus 4 --batch-size 2
```

默认显示汇总所有卡的样本进度条，包含断点中已保存的行。`--no-progress` 可切换为逐块日志。`--batch-size` 默认为 1，示例中的 2 表示每卡两条，也可以按 GPU 顺序传 `--batch-size 2,2,4,4`。每条样本保留独立梯度，多样本 CUDA OOM 时自动减半重试当前块。

如果调度器已设置可见 GPU，沿用它的设置。首次可在命令中加 `--max-blocks 4`，总共补四个缺块。每块最多 128 条。

### 跨机校验与断点

新的纯 Vinci 任务首次启动时，由一张卡用原有的 138 个 Vinci 参照 ID 逐条重算梯度向量，其他卡等待。屏幕显示 `Vinci references 10/138` 等进度，候选进度条此时仍为 0%。首次读取公开 Parquet 还会建立本地索引。每张卡都要独立重算两条参照，与共享向量的余弦相似度均达到 0.995 后才能写入候选分数。投影仍使用原实验的 108 个 SM 参数。跨架构数值差异可能改变接近阈值的排序。

可先在上面的命令末尾加 `--stage check`，只准备参照并验证各卡。检查通过后去掉它即可正式评分。续跑和搬迁时一起保留整个 `$STATE/vinci`，其中 `manifests/vinci_references.npz` 保存参照 ID 和向量，`results/features/reference.json` 记录其 SHA-256。若文件丢失或校验失败，请恢复同一份任务的原始文件。

如果旧版报 `stored reference 1 cosine ... < 0.995` 且尚未写入任何候选，更新后直接重跑。已有候选分数的旧任务和 `--source all` 仍使用旧 A100 参照。若旧任务无法通过跨卡校验，可以先将整个 `$STATE/vinci` 移至其他备份目录，再用原命令重新开始纯 Vinci 任务。禁止把两套参照计算的分数拼在一起。

运行器验证冻结的候选顺序、参照矩阵、模型及预热 LoRA；块内逐样本保存 `.partial`，完整块用原实验的 NPZ 格式原子提交。中断后重跑同一命令即可恢复，卡数可变。`--status` 在 CPU 上核验迁移状态并显示完整块的总行数。

分数齐全后，脚本自动按 Vinci 池每个任务的第 90 百分位进行投票，按总票数降序、同票按 record_key 升序，选出 132,159 条。结果在 `$STATE/vinci/manifests/selection.json`、`$STATE/vinci/manifests/selected_ids.tsv.gz` 和 `$STATE/vinci/selection-labels/icons.tsv.gz`。最后一份与旁边的 `metadata.json` 可直接交给仓库的 `scripts/prepare_subset.py`，从对应的公开 Parquet 还原训练集。最终 SFT 从原始基座开启新的一轮，预热 LoRA 只用于计算选择分数。

## 历史 final SFT 和独立 dev

仅适用于使用 `--source all` 完成选样的原始混合池。以下两步重用原 ICONS 训练与评估 worker。与前面的多卡打分共用同一个状态目录。原方案用一张卡维护单个 AdamW 优化器，严格按选择回执锁定的 `manifests/final.npy` 顺序，从原始 Qwen 基座初始化语言侧 LoRA，训练一轮。每次更新聚合最多 16 条样本，按回答 token 数归一化。每 128 条提交一次模型、优化器、调度器及 CPU/CUDA 随机状态到 `state/final.pt`，中断时可用相同的 final 命令恢复。

```bash
CUDA_VISIBLE_DEVICES=0 python -u experiments/icons/run_local.py --source all --stage final \
  --state-dir "$STATE" --data-root "$DATA" --model-dir "$BASE" --num-gpus 1

CUDA_VISIBLE_DEVICES=0 python -u experiments/icons/run_local.py --source all --stage dev \
  --state-dir "$STATE" --data-root "$DATA" --model-dir "$BASE" --num-gpus 1
```

最终 adapter 写入 `$STATE/adapters/final`。训练结束后逐块复核 ID、record_key 和全部 171,715 行的覆盖情况。dev 使用独立冻结的 64 条样本分别测原始基座和重新加载的最终 LoRA，对回答累计交叉熵按 token 数求平均。对首条样本额外做最多 12 个新 token 的贪心生成，结果保存在 `$STATE/results/dev/metrics.json`，同目录的逐例 JSON 保留原始损失和生成 token。正式测试集需另行评测。

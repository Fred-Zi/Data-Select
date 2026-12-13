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

如果调度器已设置可见 GPU，沿用它的设置。首次可在生成命令加 `--max-blocks 4`，总共补四个缺块。每块最多 128 条。每张卡加载后先重算旧运行中的两个独立参照向量，分别与其保存的 5,120 维向量计算 cosine，二者都达到 0.995 才开始写入新的候选分数。历史投影使用的 CUDA 启动参数固定为原 A100 的 108 个 SM。日志保留实测 cosine，跨 GPU 架构和 BF16 内核对数值的影响仍可能改变接近阈值样本的排序。[NVIDIA A100 架构说明](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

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

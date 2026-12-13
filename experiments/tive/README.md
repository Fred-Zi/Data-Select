# 在新机器续跑 TIVE

先按分支根目录的说明下载已归档的 TIVE 状态、固定版本的数据和基座。历史运行已完成 158,226 条样本的预热，默认只筛选 Vinci 训练池，复用混合预热 LoRA，在 1,505,863 条中选 150,586 条。可用 `--source all` 恢复原混合池。运行器从状态包中的真实 NPZ 文件统计进度，逐块校验 ID、形状和浮点数值。

在新机器的仓库根目录，激活分支文档提供的 Python 3.12、PyTorch、Qwen3-VL 和 fast_jl 环境。下面三个变量分别指向解包后的 TIVE 目录、下载的公共数据根目录和基座模型目录。

~~~bash
STATE=/path/to/state/tive
DATA=/path/to/data
MODEL=/path/to/Qwen3-VL-8B-Instruct

python experiments/tive/run_local.py --state-dir "$STATE" --stage status

CUDA_VISIBLE_DEVICES=0,1,2,3 python -u experiments/tive/run_local.py \
    --state-dir "$STATE" --data-root "$DATA" --model-dir "$MODEL" --num-gpus 4 --batch-size 2
~~~

默认显示汇总所有卡的样本进度条，包含断点中已保存的行。`--no-progress` 可切换为逐块日志。`--batch-size` 默认为 1，示例中的 2 表示每卡两条，也可以按 GPU 顺序传 `--batch-size 2,2,4,4`。每条样本保留独立梯度，多样本 CUDA OOM 时自动减半重试当前块。

每张卡各加载完整冻结基座和同一份预热 LoRA，轮流负责固定的 128 条样本块。每条样本的注意力 LoRA 梯度按完整监督 token 数归一化，沿用原运行的 BF16、8,192 维 Rademacher 投影、种子 0。fast_jl 的第四个参数会改变投影的分块及随机数，因此所有 GPU 都沿用原 A100 的 108 个 feature tiles。原断点仅包含 Janus 的候选梯度。默认模式由首个 worker 在 `vinci/results/calibration.npz` 保存首条 Vinci 的投影向量和原梯度范数。所有卡重算该条并与此基准比较，相对误差阈值均为 5%。这项检查验证本次运行和后续续跑的一致性，无法验证与历史 A100 梯度的一致性。不同 GPU 与软件栈可能产生浮点误差。

程序逐条保存当前块的进度，并原子提交完整 NPZ。中断后原命令续跑，可更改卡数。较大的公共 Vinci 分片首次访问时会验证整片 SHA-256，并按小批读取到本机的 SQLite 随机访问缓存，多个 GPU 共用。缓存默认在 "$DATA/.selection-cache"，也可用 DATA_SELECT_CACHE_DIR 指向空间充裕的本地磁盘。

| 参数 | 行为 |
| --- | --- |
| --stage status | 校验和统计已归档特征，无需 GPU、基座或数据目录 |
| --stage check | 每张卡重算同一条样本进行校准，不提交新特征 |
| --stage features --limit-blocks 4 | 最多算 4 个缺失块，适合先验证新机器 |
| --stage run（默认） | 计算全部剩余块，再按冻结算法完成选样 |
| --stage select | 不需要原始数据、模型或 GPU。仅在全池特征已齐时，运行 TIVE 的任务难度配额与种子 42 加权不放回抽样 |

最终的 "$STATE/vinci/selection-labels/tive.tsv.gz" 和同目录 metadata.json 可直接传入仓库的 prepare_subset.py。"$STATE/vinci/manifests/final.npy" 保存历史算法中的训练顺序。

仅在 `--source all` 混合池下，要复现历史最终 SFT 和 64 条独立开发集上的 token 加权 NLL，选样完成后用同样的参数分别加 `--source all --stage final --num-gpus 1` 和 `--source all --stage dev --num-gpus 1`。训练从原始基座开始、沿用原优化器和顺序，每 128 条支持断点；结果中包括 adapters/final/ 和 results/dev/metrics.json。要用多卡训练最终模型，也可以从导出的标签准备训练数据，调用仓库的多卡 SFT 入口。

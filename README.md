# Self-Filter · VinciCoder 10% → 20% → 30%

分支 `vinci30/self-filter` 提供选样标签和 Qwen3-VL LoRA 训练脚本。只读取 VinciCoder。一次连续训练覆盖所选 30% 的每条记录一次，保留三个可独立加载的 adapter。仓库中没有原始样本、基础模型或训练权重。

## 样本和步数

复用原混合池训练的 Self-Filter 评分器和冻结的初始分数。仅在 Vinci 训练候选中重新逐步贪心选样。每步取当前最高分，从剩余样本中找 CLIP 拼接向量余弦最相近的 10 条，分别减去本步分数乘相似度平方。按 record_key 升序打破平局。相似度用 FP32 分块矩阵乘法穷举，更新用 FP64。浮点归约次序可能与逐条矩阵向量实现略有差异。

全部方法统一以 **1,505,863** 为计算预算的基数（`budget_population`），累计条数按比例四舍五入。本方法有 **1,505,863** 条有效候选（`population`），最终取 451,759 条，约占本方法有效候选的 30.00%。六种方法的训练条数和更新步数一致，各自的去重和留出规则保持不变。下表按 4 张 GPU、单卡 batch 上限 2、梯度累积 2 计算。

| 本段新增 | 新增条数 | 累计条数 | 优化器更新步数范围 | 保存目录 |
| --- | ---: | ---: | ---: | --- |
| 0–10% | 150,586 | 150,586 | 1–9,412 | `checkpoint-10pct` |
| 10–20% | 150,587 | 301,173 | 9,413–18,824 | `checkpoint-20pct` |
| 20–30% | 150,586 | 451,759 | 18,825–28,236 | `checkpoint-30pct` |

每段独立打乱，默认 seed 为 42。每段更新次数等于最长一段的条数除以全局 batch 上限后向上取整。尾部不足一批时在段内均分，不补样、不丢样、不跨段拼批。在段间保留优化器、学习率和随机状态。因此三个点可比较同一条训练轨迹中的累计预算效果。前两点未单独走完整个学习率衰减周期，30% 也采用分段顺序，和全量随机打乱的实验应分开报告。

## 启动

在仓库根目录使用 Python 3.12、Linux 和支持 BF16 的 NVIDIA GPU。已有可用环境可以跳过创建虚拟环境。

```bash
git fetch origin
git switch vinci30/self-filter
git pull --ff-only origin vinci30/self-filter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/train.txt

MODEL=/path/to/model/Qwen3-VL-8B-Instruct
RAW=/path/to/hf/hub
bash run.sh --plan --num-gpus 4 --batch-size 2 --grad-accum 2
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh \
  --model-dir "$MODEL" --raw-dir "$RAW" \
  --num-gpus 4 --batch-size 2 --grad-accum 2
```

将路径替换为机器上的实际目录。脚本自动启动单机多进程，每张卡放一份完整模型。单卡可改为 `CUDA_VISIBLE_DEVICES=0` 和 `--num-gpus 1 --batch-size 1 --grad-accum 16`。显存不足可在新实验中减小单卡 batch 并增大累积数。保持三等分需要全局 batch 上限至少为 2。

- `--raw-dir` 接受 Parquet 所在目录、HF Hub 缓存根、数据集缓存目录或固定版本的 snapshot。缺文件时从 Hub 按固定版本补到缓存。可用 `--cache-dir` 指定缓存位置，或加 `--local-only` 禁止下载。只支持公开 Parquet 的行号。标签和所用分片会校验 SHA-256。
- `--data-dir` 默认是 `work/self-filter`，包含 `train.jsonl`、相对路径图片和 `prepared.json`。再次执行时校验并复用。迁移时复制整个目录。不要手工调整行序。
- `--output-dir` 默认是 `runs/self-filter`。每步写 `logging.jsonl`，包含 loss、学习率、梯度范数、样本数和监督 token 数。每 500 步保存一个恢复点，保留最近两个和全部比例点。用 `--save-steps` 调整间隔。
- 中断后在同一命令末尾加 `--resume`。会从最近保存的完整断点继续，重跑尚未保存的步数。保持模型路径、卡数、batch、累积、种子、学习率和 token 预算一致。可先加 `--stop-after 10`，后续去掉此参数并加 `--resume`。评测时给 `eval/vinci` 的 `--lora-ckpt` 传对应的比例目录，如 `runs/self-filter/checkpoint-20pct`，配合同一基础模型。只做推理需要 `adapter_config.json` 和 `adapter_model.safetensors`。继续训练需保留完整输出目录。

## 分开准备和训练

以下命令与上述一键脚本二选一。只做准备时可仅安装 `envs/prepare.txt`。

```bash
python scripts/prepare_subset.py --raw-dir "$RAW" --output-dir work/self-filter
CUDA_VISIBLE_DEVICES=0,1,2,3 python -u scripts/train.py \
  --model-dir "$MODEL" --data-dir work/self-filter --output-dir runs/self-filter \
  --num-gpus 4 --batch-size 2 --grad-accum 2
```

## 训练和复核

本分支用 PyTorch 和 PEFT 显式分配每步样本。默认单轮，语言层 LoRA r=16、alpha=32、dropout=0.05，冻结视觉模块，AdamW 峰值学习率 1e-4、权重衰减 0.01、3% warmup 后余弦衰减。监督回答及结束符，按全局监督 token 数归一化梯度。支持梯度检查点、分块交叉熵。默认 `--dynamic-batch 8192` 按每卡填充后的 token 数拆分微批，单条长样本独立处理，保留全局步数。最大上下文 32,768，遇到无效样本会报错。

`assets/vinci.tsv.gz` 仅含顺序、分段、来源、文件、原始行号和记录 ID。`selection_rank` 从 1 开始，`row_index` 从 0 开始，`band_end_percent` 表示本条在哪段首次加入。前缀对应累计选集，层内排列不一定代表可跨簇或跨任务比较的分数。分母、来源和哈希见 `assets/metadata.json`。以下检查均无需模型和原始数据。

```bash
python scripts/check_labels.py
python -m unittest discover -s tests
```

## 推理

运行 `python -m pip install -r envs/infer.txt` 后，按[推理指南](INFERENCE.md)批量生成三个预算点的预测。支持单机多卡、断点续跑和只处理已有 checkpoint。

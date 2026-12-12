# VinciCoder 评测

这个分支在 Linux 上评测 Qwen3-VL 基座和已训练的 PEFT LoRA。一次运行会准备公开测试集，生成预测，在隔离的评分环境中执行本地指标，并使用 Poixe 的 `gpt-6-luna` 计算 ChartMimic High-L。输入只需基座、LoRA checkpoint 和裁判 API key。

## 开始评测

默认在 Linux 上直接评测，无需 Docker 或 Apptainer。推理可复用 Python 3.12 训练环境和一张或多张支持 BF16 的 GPU。评分使用独立的 CPU Python 3.11 环境。评分节点需要能以普通用户运行 Bubblewrap（`bwrap`），并具备 TeX、Poppler 和 Chromium 所需的系统库。系统依赖与集群安装步骤见[原生环境安装说明](evaluation/vinci/NATIVE_SETUP.md)。

```bash
git fetch origin
git switch eval/vinci
git pull --ff-only
python -m pip install -r envs/eval.txt

CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_vinci.py \
  --base-model /path/to/Qwen3-VL-8B-Instruct \
  --lora-ckpt /path/to/prism30-vinci/checkpoint-N \
  --api-key
```

把 `checkpoint-N` 换成本次 Vinci SFT 的实际轮末 checkpoint。脚本从终端隐藏读取 API key。Slurm 等非交互作业可以用 `VINCI_JUDGE_API_KEY` 或 `POIXE_API_KEY` 环境变量，并省略 `--api-key`。基座和 adapter 也可以是 Hugging Face 仓库 ID，支持 `owner/repo@revision`。模型需要与这份 LoRA 匹配。

首次运行会下载测试数据到 `work/vinci-eval/inputs`，并安装评分环境到 `work/vinci-eval/native`。可以先在有网节点运行 `python scripts/setup_vinci_native.py` 完成安装，再提交 GPU 作业。在多个作业间共享评分环境时，安装用 `--prefix /shared/vinci-native`，评测用 `--native-dir /shared/vinci-native`。

脚本会打印结果目录，通常为 `runs/vinci-eval/<checkpoint名称>-<标识>/`。可传 `--output-dir runs/vinci-prism30` 指定目录。已有预测时，沿用原输出目录即可续跑。切换评分环境会重新计算本地指标。

### 多卡生成预测，换节点评分

在 GPU 节点运行一次下面的命令。将基座和 LoRA 路径换成训练时实际使用的目录，`OUT` 指向两个阶段都能访问的位置。生成阶段无需 API key、Bubblewrap 或 TeX。

```bash
BASE=/path/to/Qwen3-VL-8B-Instruct
LORA=/path/to/prism30-vinci/checkpoint-N
OUT=runs/eval-prism30-vinci-b2

CUDA_VISIBLE_DEVICES=0,1,2,3 python -u scripts/eval_vinci.py \
  --phase generate --base-model "$BASE" --lora-ckpt "$LORA" \
  --output-dir "$OUT" --num-gpus 4 --batch-size 2
```

`--num-gpus 4` 会在同一台机器的四张卡上各加载一份基座和 LoRA。`--batch-size 2` 表示每张卡一次最多推理两道不同的题，四卡合计最多八道。直接用 `python` 启动即可。若 Slurm 已设置 `CUDA_VISIBLE_DEVICES`，保留调度器分配的值，省略命令开头的变量赋值。默认设置是单卡、每批一题。SVG 使用三束采样，长输出会增加显存占用。

小试可在生成命令末尾加 `--limit 4`，每个分组各保存前四条预测。如果限制落在一批中间，脚本会算完整批，只保存请求的题数，以便续跑时保持相同的组批。沿用同一基座、LoRA、输入、每卡 batch size 和输出目录重跑，可补齐剩余预测，卡数可以改变。沿用旧版预测目录时用 `--batch-size 1`。调节每卡 batch size 时请换输出目录，尤其是 SVG 的采样结果可能随组批改变。

生成完成后，在评分节点的仓库根目录设置相同的 `OUT`，运行以下两步。如果两台机器没有共享存储，先复制完整输出目录（含隐藏文件）。如果用了自定义测试数据目录，两步都传入对应的 `--inputs`。小试评分也要带上生成时的 `--splits` 和 `--limit`。

```bash
OUT=runs/eval-prism30-vinci-b2
python -u scripts/eval_vinci.py --phase score --output-dir "$OUT"
python -u scripts/eval_vinci.py --phase judge --output-dir "$OUT" --api-key
```

### 测试集与指标

| 分组 | 样本数 | 指标 |
| --- | ---: | --- |
| `chart600`、`chart1800` | 600、1,800 | 各自计算执行率、四项低层指标的平均值、视觉裁判 High-L |
| `svg` | 1,000 | UniSVG 低层、高层和综合分 |
| `web` | 484 | Design2Code 四项布局指标平均值和去文字 CLIP |
| `plot` | 100 | Image2Struct LaTeX 渲染成功率和 EMS |
| `chem` | 128 | 生成程序执行成功且 SMILES 有效的比例、Tanimoto 相似度 |

在同一命令末尾加 `--splits chart600 --limit 2` 可以先跑通两例，包括成功渲染后的裁判请求。正式评测去掉这两个选项即可。裁判将参考图和模型渲染图发给指定服务，每个成功渲染的 Chart 样本对应一次有效评分，两组合计最多 2,400 个样本。其他任务使用本地指标。可用 `--judge-model` 和 `--judge-base-url` 更换兼容服务。

结果在 `metrics.csv` 和 `metrics.json`，逐例预测、评分和裁判回执也保存在同一输出目录。Chart High-L 按该分组全部样本汇总，模型渲染失败计零，API 错误留待重试。报告 High-L 时请注明裁判模型。本分支使用 Transformers 推理，历史实验的部分任务使用 vLLM。比较不同 checkpoint 时，建议统一推理入口、每卡 batch size 和裁判模型。

单独准备测试数据可运行 `python scripts/eval_vinci.py --phase prepare`。已有测试数据可通过 `--inputs /path/to/inputs` 复用。

## 训练与选样

本仓库提供 17 份压缩选样清单。用 `scripts/prepare_subset.py` 将一份清单还原为训练数据，用 `scripts/train_sft.sh` 在指定的数据和权重上做一轮 LoRA SFT。已有筛选结果时，直接执行训练命令即可。

## 环境

在仓库根目录操作。训练环境使用 Linux、Python 3.12、支持 BF16 的 NVIDIA GPU，以及与 PyTorch 构建兼容的驱动。参考环境使用 CUDA 13.0 版 PyTorch。只准备数据时可将依赖文件换成 `envs/prepare.txt`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r envs/train.txt
```

## 用已筛选的数据训练

`--data-dir` 指向**直接包含 `train.jsonl` 的目录**，可使用任意目录名。下面用已准备好的 VinciCoder 和本地基座模型训练，单次运行只读取指定的那份数据。将 `MODEL` 换成训练机上的实际路径。

```bash
DATA_DIR=work/prism40-local-b2-a8/prepared/VinciCoder
MODEL=/path/to/Qwen3-VL-8B-Instruct
OUTPUT_DIR=runs/prism40-vinci-base

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 bash scripts/train_sft.sh \
  --data-dir "$DATA_DIR" --model "$MODEL" --output-dir "$OUTPUT_DIR" \
  --batch-size 8 --grad-accum 2
```

每份输入训练 1 个 epoch。四卡示例的有效 batch 为 4 × 8 × 2 = 64。只传 `--data-dir` 和 `--model` 也可以启动，脚本会在 `runs/` 下创建独立目录保存日志和 adapter checkpoint。可加 `--print-command` 预览。模型文件和图片都在本地时可加 `--local-only`。

| 想用的起始权重 | SFT 参数 |
|---|---|
| 基座或完整模型 checkpoint | `--model /path/to/model`，也支持 Hugging Face 基座模型 ID，例如 `Qwen/Qwen3-VL-8B-Instruct` |
| 现有 LoRA checkpoint | `--model /path/to/checkpoint-N`，按 adapter 配置加载对应基座和 LoRA 权重 |
| LoRA 对应的基座已搬迁 | `--model /new/path/to/base --init-adapter /path/to/checkpoint-N` |

使用其他 ms-swift 支持的模型时，图文数据须搭配能处理图片的模型。若模型架构或对话模板有多个候选，可用 `--model-type` 和 `--template` 显式指定。

用以前的 LoRA 训练另一份数据时，把 `--data-dir` 换成新数据目录，`--model` 换成实际的 checkpoint，再选一个新的输出目录。这会用新优化器训练一轮。继续同一次中断的训练时，沿用原数据和 batch 设置，传入 `--resume-from-checkpoint "$OUTPUT_DIR/checkpoint-实际步数"`。脚本会复用原输出目录，并让训练器恢复 checkpoint 的权重、优化器、调度器和步数。

通用 SFT 默认学习率为 1e-4、上下文上限 32,768、LoRA rank 16、alpha 32、单卡微批 1、梯度累积 16，仅监督最后一轮回答。各方法的历史训练设置保存在各自分支的 `experiments/`。

### 按长度动态组批

已有 PRISM 30% VinciCoder 的 `train.jsonl` 时，将 `DATA_DIR` 设为其所在目录。下面的双卡示例每次更新使用 16 条样本。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/train_sft.sh \
  --data-dir "$DATA_DIR" --model "$MODEL" --output-dir runs/prism30-vinci-dynamic \
  --batch-size 8 --grad-accum 1 --dynamic-batch 8192
```

`--batch-size` 控制每卡每个逻辑批次的样本数。`--dynamic-batch 8192` 按图文编码后的长度，把连续样本拆成更小的微批。每次前向的预算按“最长序列 × 样本数”计算，多卡采用共同的微批边界。单条超过预算的样本独自计算，仍受原有 `--max-length` 限制。若显存压力大，可以把预算降到 4096；即使单条运行也可能超过显存。

单独写 `--dynamic-batch` 使用 8192 tokens 的预算。通用入口在动态模式下默认每卡逻辑批次为 8，默认积累步数为 `max(1, 16 // batch_size)`。从已有 checkpoint 启用动态组批时，显式沿用原来的进程数、`--batch-size` 和 `--grad-accum`，这样优化器步数和数据游标仍然对应。改变物理微批可能改变 dropout 的随机结果。

## 从标签单独准备数据

在 `baseline/prism` 分支，以下命令从本地原始 Parquet 提取 PRISM 40% 的视觉 JanusCode 样本。把 `--raw-dir` 换成原始数据的实际路径。每份清单选择一个新建或空的输出目录。

```bash
python scripts/prepare_subset.py \
  --labels selection-labels/prism/JanusCode-top40.tsv.gz \
  --raw-dir /path/to/JanusCode-800K \
  --output-dir work/prepared/janus-top40
```

准备结束后，将 `work/prepared/janus-top40` 传给训练命令的 `--data-dir`。数据目录包含 `train.jsonl`、`images/` 和 `prepared.json`。准备记录保存标签和训练文件的 SHA-256、样本数与来源版本。图片在 JSONL 中使用绝对路径，复用时应保持图片路径可访问。

省略 `--raw-dir` 或指定的目录不存在时，脚本会从 Hugging Face 缓存读取固定版本的分片，自动下载缓存中缺少的部分。用 `--cache-dir DIR` 指向已有的 Hub 缓存，加 `--local-only` 可完全离线。多次传入 `--raw-dir` 时，已存在的目录优先；如果所有目录都存在，缺少分片会报告具体文件名。小试可在准备命令加 `--limit 2`，并为小试选择单独的数据和训练输出目录。单个入选样本也可能需要下载整个原始分片。

## 复现 PRISM Top 40% 实验

PRISM 的 40% 标签包含 547,292 条 VinciCoder 和 104,370 条视觉 JanusCode 样本。要复现这一实验的固定洗牌、末批补齐及学习率计划，可使用 `scripts/train_prism40.py`，它也支持先训练 VinciCoder，再从其轮末 LoRA 开始训练 JanusCode。命令与各阶段产物见 [PRISM Top 40% 训练指南](experiments/prism/top40/README.md)。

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

各分支的 `configs/default-selection.txt` 记录默认标签路径。main 默认 Focus Top，PRISM 默认 VinciCoder 10%，ScalSelect 默认 VinciCoder。例如在准备命令中使用 `--labels selection-labels/baselines/datatailor.tsv.gz`，会得到含两个来源的 192,604 条样本，可作为一份数据传给 SFT。

用 `git switch baseline/prism` 等命令切换研究代码。main 的 experiments/ 收录 Focus、图文区域分析、困惑度诊断和 Table 3 评测，baseline 分支的 experiments/ 收录各自的实验代码与配置。这些历史程序沿用运行时文件布局和冻结的中间产物；从公开数据直接训练使用上面的 scripts/ 入口。各方法候选池的分母与 ID 编码有差异，跨方法比较用“数据集仓库、revision、公开分片、分片内行号”匹配。字段和校验方式见 [标签说明](selection-labels/README.md)。

数据集版本分别固定为 [JanusCode-800K](https://huggingface.co/datasets/QiushiSun/JanusCode-800K/tree/85d0a762853d98ddeca92e2de64189063809c010) 和 [VinciCoder-1.6M-SFT](https://huggingface.co/datasets/DocTron-Hub/VinciCoder-1.6M-SFT/tree/974a038fb6f695e7a935112d4df430926fc468b3)。

## 在 Codex 中使用

打开本仓库，调用 `$train-selected-data`，例如“用 PRISM 的 JanusCode 20% 标签，只重建前两条到 work/prism-check”。若需要训练，可说明数据清单、显卡和输出目录。详见 [skill](.agents/skills/train-selected-data/SKILL.md)。

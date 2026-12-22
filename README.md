# ICONS 和 TIVE 的 VinciCoder 分段 SFT

分支 `vinci30/icons` 和 `vinci30/tive` 共用同一套脚本。省略 `--methods` 时运行分支名对应的方法。在任一分支都可按顺序跑两套训练和六个 adapter 的推理，过程中无需切换分支。其他六种方法的已有 checkpoint 也可直接[批量推理](INFERENCE.md)。

## 使用筛选机上已有的分数

脚本只读 `migration/tive-icons` 完成后保存的 Vinci 分数，复用原始 10% 名单。无需重新计算梯度、安装 fast-jl 或准备 Janus。默认读取以下文件。

```text
work/selection/
├── icons/vinci/
│   ├── manifests/{plan.json,selection.json,final.npy}
│   └── results/scores.npz
└── tive/vinci/
    ├── manifests/{plan.json,selection.json,final.npy}
    └── results/instance_scores.npz
```

原来的 `selection-labels/*.tsv.gz` 只有首档，无法单独恢复 30%。`assets/{icons,tive}.npz` 为按迁移分支 a8a9354 的训练集 ID 生成的公开分片坐标索引。导入时校验分数 ID、旧选样回执、原始首档与数据版本。各档标签会写到 `work/vinci30-labels/<方法>/`，不修改筛选目录。

## 启动

Linux、Python 3.12、支持 BF16 的 NVIDIA GPU。建议在独立目录运行，避免在其他实验运行期间切换分支。可复用之前的训练环境。将 MODEL、RAW 和 STATE 换成本机路径。

```bash
python -m pip install -r envs/infer.txt
MODEL=/path/to/Qwen3-VL-8B-Instruct
RAW=/path/to/hf/hub
STATE=/path/to/selection-repo/work/selection

bash run.sh --methods icons tive --phase labels --state-root "$STATE"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run.sh \
  --methods icons tive --phase all --state-root "$STATE" \
  --model-dir "$MODEL" --raw-dir "$RAW" --raw-local-only \
  --num-gpus 4 --batch-size 2 --grad-accum 2 --dynamic-batch 8192 \
  --save-steps 500 --resume --infer-batch-size 1
```

- `--phase labels` 可选，仅导出并核验标签。加 `--plan` 可在没有分数、数据或 GPU 时查看步数和路径，计划不会验证筛选文件。
- `--phase all` 先检查所选方法的标签，再按参数顺序依次准备和训练，最后依次生成各比例点的 Vinci 测试预测。每种方法都从同一基础模型独立训练，推理只加载对应 LoRA。执行过程中任一阶段失败会停止。只做 SFT 使用 `--phase train`（默认）。只推理见 [INFERENCE.md](INFERENCE.md)。
- `--raw-local-only` 禁止补下载训练集，评测输入首次仍可联网获取。完全离线时提前准备测试输入，改用 `--local-only --inputs /path/to/inputs`。去掉离线参数可从固定 HF 版本补下载缺失的训练分片。RAW 支持 Parquet 所在目录、HF hub 或数据集缓存目录。
- `--methods icons` 或 `--methods tive` 单独运行。单个方法可传 `--state-dir work/selection/icons` 或其 `vinci` 子目录，还可用 `--data-dir` 和 `--output-dir` 覆盖单个方法的准备目录与训练输出目录。
- 只用调度器分配给你的 GPU。若作业已设置 `CUDA_VISIBLE_DEVICES`，请沿用它并相应修改卡数。单卡示例为 `--num-gpus 1 --batch-size 1 --grad-accum 16`。训练中断后保持 batch、卡数、累积、学习率、动态预算、seed 和模型路径一致，重跑带 `--resume` 的原命令。可先加 `--stop-after 10`，随后去掉并续训。

## 对齐八个方法

所有方法按统一基数 1,505,863 计算预算，保留各方法自己的训练候选池。每条样本只训练一次，每段独立打乱，每段使用相同的优化器更新次数。按全局 batch 上限 16 计算如下。

| 新增范围 | 新增条数 | 累计条数 | 保存步数 | 目录 |
| --- | ---: | ---: | ---: | --- |
| 0–10% | 150,586 | 150,586 | 9,412 | `checkpoint-10pct` |
| 10–20% | 150,587 | 301,173 | 18,824 | `checkpoint-20pct` |
| 20–30% | 150,586 | 451,759 | 28,236 | `checkpoint-30pct` |

ICONS 保留 1,321,593 条训练候选，按五个域各自的第 90 百分位计算票数，票数降序、记录 ID 升序。原始 132,159 条全部保留，第一段再加入 18,427 条。最终 451,759 条占本方法候选池约 34.18%。

TIVE 保留原始的 150,586 条及其顺序。20% 和 30% 按原任务平均梯度范数分配累计配额，在各任务余下样本中按 `exp(0.001 × influence)` 无放回抽取增量。增量 RNG 使用 `[42, 阶段号]`。若取整导致某任务配额下降，则对剩余容量分配新增名额。扩展集按已有首段嵌套，独立重抽各比例会得到不同结果。

单轮连续训练，语言侧 LoRA r=16、alpha=32、dropout=0.05，峰值学习率 1e-4，整轮 3% warmup 和余弦衰减。中间点延续优化器与学习率。每卡动态微批按填充后 8,192 token 预算拆分，单个长样本独立执行。单条超长输入仍可能超出显存。

## 数据和输出

| 参数 | 默认目录与内容 |
| --- | --- |
| `--state-root` | `work/selection/<方法>/vinci`，旧分支只读结果 |
| `--labels-root` | `work/vinci30-labels/<方法>`，分段标签及来源哈希 |
| `--data-root` | `work/vinci30/<方法>`，按标签准备的图像和 train.jsonl |
| `--runs-root` | `runs/vinci30/<方法>`，logging.jsonl、断点和三个 adapter |
| `--predictions-root` | `runs/vinci30-inference/<方法>/checkpoint-XXpct/`，预测与生成配置 |

以上各 root 参数均传共同父目录。已准备内容会校验复用。以下复核命令不启动训练。

```bash
python scripts/check_labels.py --labels work/vinci30-labels/icons/vinci.tsv.gz
python scripts/check_labels.py --labels work/vinci30-labels/tive/vinci.tsv.gz
python -m unittest discover -s tests
```

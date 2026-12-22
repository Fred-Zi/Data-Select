# VinciCoder 分阶段推理

所有 `vinci30/*` 分支都可以读取八种方法的 checkpoint。只生成预测，不调用评分 API，无需 Docker、API Key 或训练集。每次运行一个模型，每张 GPU 放一份基础模型和同一个 adapter，分摊不同样本。每个比例点共 4,112 条，涵盖 chart600、chart1800、svg、web、plot 和 chem。

## 准备环境和输入

使用训练时的 Python 3.12 环境和同一份本地 Qwen3-VL-8B-Instruct 权重。在仓库根目录执行。

```bash
python -m pip install -r envs/infer.txt
MODEL=/path/to/Qwen3-VL-8B-Instruct
INPUTS=work/vinci-eval/inputs
python scripts/infer.py --prepare-only --inputs "$INPUTS"
```

已有 `eval/vinci` 的测试输入时，直接把 `INPUTS` 指向包含六个分集的目录即可。首次联网运行会准备缺失的输入。离线节点请预先准备或复制整个输入目录并加 `--local-only`。训练集的 HF 缓存目录与评测输入目录分别设置。

## 批量推理

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -u scripts/infer_runs.py \
  --base-model "$MODEL" --inputs "$INPUTS" --local-only \
  --runs-root runs/vinci30 --predictions-root runs/vinci30-inference \
  --methods random perplexity coincide scalselect self-filter datatailor icons tive \
  --percents 10 20 30 --num-gpus 4 --batch-size 1 --only-ready
```

- `--runs-root` 指向各方法的共同父目录，下面应有例如 `random/checkpoint-10pct/progress.json` 及 adapter 文件。跨仓库可用绝对路径。加 `--plan` 仅检查队列。
- 默认需要指定方法的三个比例点都已保存。加 `--only-ready` 只处理本次启动时已完成的 checkpoint，跳过缺失的目录，若一个都没找到会报错。不会轮询训练进度。后续重新运行即可补齐。请按作业分配选择空闲 GPU。
- `--percents 30` 只推理 30% 的 checkpoint。每个模型有自己的进度条和输出目录，例如 `runs/vinci30-inference/random/checkpoint-30pct/`。切勿与训练输出共用目录。
- 重跑同一命令自动跳过已完成的预测，第一批开始前会校验输入、模型权重和 adapter。可以更换 GPU 数量。批大小、模型、输入或解码设置变化时使用新输出目录。
- `--batch-size` 为每卡推理 batch，和 SFT 的动态 batch 相互独立。默认 1。

## 推理单个 adapter

已有单独复制的 adapter 时，仅需要 `adapter_model.safetensors` 和 `adapter_config.json`。以下命令不读取训练进度文件。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -u scripts/infer.py \
  --base-model "$MODEL" --inputs "$INPUTS" --local-only \
  --lora-ckpt runs/vinci30/icons/checkpoint-30pct \
  --output-dir runs/vinci30-inference/icons/checkpoint-30pct \
  --num-gpus 4 --batch-size 1
```

可用 `--splits chart600 --limit 4` 试跑。每张卡独立加载模型。后续用同样的 batch 和输出目录执行完整命令即可。

## 转到评测机

将对应推理输出目录整体复制到评测机，包括 `model.json` 和 `predictions/`。在 `eval/vinci` 分支使用同一版测试输入和原来的评分环境。对每个方法的每个比例点分别传入自己的推理输出目录，例如

```bash
python scripts/eval_vinci.py --phase score \
  --inputs "$INPUTS" --output-dir runs/vinci30-inference/icons/checkpoint-30pct
```

图表的模型裁判仍按 `eval/vinci` 指南另行运行。当前推理脚本不会提交任何付费请求。

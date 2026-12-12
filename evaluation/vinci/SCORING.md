# VinciCoder 本地评分环境

`all` 和 `score` 默认使用原生 Linux 评分环境。初次安装会获取 Python 3.11 的 CPU 依赖、Chromium、评测实现和模型权重。CLIP 和 AlexNet 三份权重合计约 2.31 GB。固定版本、来源和 SHA-256 见 [assets.json](score_runtime/assets.json)。

## 使用原生 Linux 环境

在配置好系统依赖的有网机器上，可提前安装到共享文件系统。省略 `--prefix` 与 `--native-dir` 时使用仓库的 `work/vinci-eval/native`。见[原生环境安装说明](NATIVE_SETUP.md)。

```bash
python scripts/setup_vinci_native.py --prefix /shared/vinci-native
python scripts/eval_vinci.py --phase score --native-dir /shared/vinci-native \
  --output-dir runs/eval-prism30-vinci
```

上面的 `score` 命令读取已有的全量预测。只生成了部分样本时，传入生成时相同的 `--splits` 和 `--limit`。原生评分用 Bubblewrap 在断网的进程里逐例运行模型生成的代码。完整运行会先用一条参考 SMILES 检查能否启动评分进程、读取资源并写入结果，再开始 GPU 推理。

如果 GPU 节点禁止普通用户使用 Bubblewrap，可在该节点单独运行 `--phase generate`，在支持 Bubblewrap 的 Linux 节点上复用相同的测试输入与完整输出目录，运行 `--phase score`，再运行 `--phase judge`。只有裁判阶段会将图表图像发送到指定 API。

## 预先构建 Docker 镜像

已有 Docker 作业可以继续使用 `--score-backend docker`。首次使用时自动构建评分镜像，也可以在仓库根目录预建并指定镜像。

```bash
docker build -t vinci-eval-scorer:local evaluation/vinci/score_runtime
export VINCI_SCORER_IMAGE=vinci-eval-scorer:local
```

## 在 Apptainer 集群运行

在支持 Docker 的 Linux 机器上完成上面的构建，并导出镜像。用同一 CPU 架构的 Linux 环境生成 SIF，将 SIF 拷贝到评测节点。

```bash
docker save -o vinci-eval-scorer.tar vinci-eval-scorer:local
apptainer build vinci-eval-scorer.sif "docker-archive://$PWD/vinci-eval-scorer.tar"
export VINCI_SCORER_SIF="$PWD/vinci-eval-scorer.sif"
```

已有作业仅设置 `VINCI_SCORER_SIF` 或 `VINCI_SCORER_IMAGE` 也会选择相应后端；使用 `--score-backend native` 可以显式选择原生评分。

评分节点需要允许 Apptainer 的 `--containall --cleanenv --net --network none` 以及按样本挂载工作目录。如果集群禁用了用户网络命名空间，可以在 Docker 节点运行 `score`，并使用同一组输入和推理输出。Apptainer 的 CPU 和内存额度由集群作业管理器分配。

## 指标和续跑

| 分片 | 样本数 | 计算方式 |
| --- | ---: | --- |
| `chart600` / `chart1800` | 600 / 1,800 | ChartMimic 的代码执行率，以及文本、布局、图表类型、颜色四项 F1 的平均值。执行失败记零。High-L 使用单独的图像裁判。 |
| `svg` | 1,000 | 按上游规则修复、渲染 SVG。Low-L 取 SSIM 与 `1 − LPIPS` 的均值，High-L 为 CLIP 相似度，总分为 `0.4 × Low-L + 0.6 × High-L`。分母是成功渲染数。 |
| `web` | 484 | Design2Code 的区块、文本、位置、颜色四项平均为 Low-L，CLIP 相似度为 High-L。 |
| `plot` | 100 | HELM 的 LaTeX 编译成功率及渲染图的 Earth Mover’s Similarity（EMS）。编译失败记零。 |
| `chem` | 128 | Python 成功执行且 SMILES 有效的比例，另算预测和参考分子的 Morgan 指纹 Tanimoto 相似度。无效预测的相似度记零。 |

每条样本的原始指标在 `scores/<split>/<id>.json`，成功渲染的图表在 `renders/<split>/<id>.png`。`reports/<split>.json`、`metrics.json` 和 `metrics.csv` 以百分数报告汇总指标。评分环境或样本缺失等错误写入 `score_errors/`，相应分片保留不完整状态。修复后用同一输出目录重跑，代码会核对模型预测、参考、图片与评分实现的指纹，只重新计算失效的条目。更改评测范围或重新生成预测后可再运行 `judge`；仍匹配的逐条裁判结果会复用。

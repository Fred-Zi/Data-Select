# VinciCoder 本地评分环境

`all` 和 `score` 在第一次运行时会用 Docker 构建 CPU 评分镜像。Linux 主机需要能访问 Docker daemon，构建阶段需要联网获取 Debian 包、Python 包、Chromium、评测实现和权重。公开评测代码和模型文件的版本、下载地址及 SHA-256 见 [assets.json](score_runtime/assets.json)。其中 CLIP 和 AlexNet 三份权重合计约 2.31 GB，另外还需为镜像及构建缓存预留磁盘。后续在同一台机器上可以复用已有镜像。

`all` 会先在输出目录的 `scratch/` 下用一条参考 SMILES 验证容器权限和读写挂载，再开始模型推理。每条模型回复在一个独立的离线容器内执行。主机上只有该条样本的临时目录被挂载；评分容器使用 CPU，裁判 API 密钥由主机上的 `judge` 阶段读取。默认 Docker worker 使用两个 CPU 核，普通分片的内存上限为 8 GiB，网页评分上限为 32 GiB，以支持超长页面截图。`generate` 阶段可单独在 GPU 节点运行。

## 预先构建 Docker 镜像

在仓库根目录运行以下命令。`VINCI_SCORER_IMAGE` 也可指向已经加载到本地 Docker 的完整镜像 ID。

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

# VinciCoder 表 3 对齐评测

四个模型均使用各自完整权重重新生成。前三行为同训练协议 10% LoRA；official_full_sft 为作者全量 SFT 官方权重（非本地同协议 100% LoRA）。论文行不是本机实测。旧 Chart200/HTML200 不并入此表。

ChartMimic v2 两份公开 Direct 分开汇总：600 / 1800；未取得作者精确 ID 前不宣称其中一个等同论文分母。Plot 取 i2s-latex/plot 公开 test，ChemDraw 取 CoSyn chemical validation 的 128 例。均为单轮直接生成，greedy、seed42，context 16384，Chart/plot 4096、Web/SVG 8192、Chem 2048 输出上限。以百分制显示。

## 同一测试输入的统一对比（列顺序同表 3）

Chart 的本机主表显示 direct_600，direct_1800 另表报告，不将两组混合。论文所用 Chart ID 未确认；文献行仅供参照。五域各自统计，不求跨域平均。

| 模型 | Chart Exec. | Chart Low | Chart High | SVG Low | SVG High | SVG Score | Web Low | Web High | Plot Render | Plot EMS | Chem Exec.* | Chem Tani. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| focus_top | 86.67 | 71.72 | — | 71.82 | 87.46 | 81.20 | 65.39 | 85.71 | 59.00 | 42.26 | 79.69 | 47.65 |
| focus_bottom | 86.50 | 70.88 | — | 71.11 | 86.57 | 80.38 | 63.62 | 85.70 | 50.00 | 35.95 | 28.91 | 53.01 |
| random | 85.00 | 70.70 | — | 72.85 | 87.88 | 81.87 | 57.89 | 84.76 | 52.00 | 37.74 | 81.25 | 49.57 |
| official_full_sft | 87.00 | 71.14 | — | 83.85 | 94.19 | 90.05 | 70.36 | 85.93 | 72.00 | 52.09 | 89.06 | 58.84 |
| 文献：Full SFT（表 8） | 88.3 | 75.6 | 78.9 | 78.4 | 93.7 | 87.6 | 86.8 | 87.9 | 72.3 | 50.7 | 85.9 | 59.3 |
| 文献：SFT+ViRL（表 3） | 91.6 | 78.9 | 80.6 | 77.1 | 94.1 | 87.3 | 88.4 | 89.3 | 77.3 | 57.8 | 88.3 | 62.6 |

## chart600

| 模型 | 生成 | 已评分 | Exec.Rate | Low-L | High-L |
|---|---:|---:|---:|---:|---:|
| focus_top | 600/600 | 600/600 | 86.67 | 71.72 | — |
| focus_bottom | 600/600 | 600/600 | 86.50 | 70.88 | — |
| random | 600/600 | 600/600 | 85.00 | 70.70 | — |
| official_full_sft | 600/600 | 600/600 | 87.00 | 71.14 | — |

## chart1800

| 模型 | 生成 | 已评分 | Exec.Rate | Low-L | High-L |
|---|---:|---:|---:|---:|---:|
| focus_top | 1800/1800 | 1800/1800 | 88.89 | 74.60 | — |
| focus_bottom | 1800/1800 | 1800/1800 | 89.89 | 75.35 | — |
| random | 1800/1800 | 1800/1800 | 88.28 | 74.49 | — |
| official_full_sft | 1800/1800 | 1800/1800 | 88.94 | 74.35 | — |

## web

| 模型 | 生成 | 已评分 | Low-L | High-L |
|---|---:|---:|---:|---:|
| focus_top | 484/484 | 484/484 | 65.39 | 85.71 |
| focus_bottom | 484/484 | 484/484 | 63.62 | 85.70 |
| random | 484/484 | 484/484 | 57.89 | 84.76 |
| official_full_sft | 484/484 | 484/484 | 70.36 | 85.93 |
| 论文 Full SFT（表8） | — | — | 86.8 | 87.9 |
| 论文 SFT+ViRL（表3） | — | — | 88.4 | 89.3 |

## plot

| 模型 | 生成 | 已评分 | Ren.Succ. | EMS |
|---|---:|---:|---:|---:|
| focus_top | 100/100 | 100/100 | 59.00 | 42.26 |
| focus_bottom | 100/100 | 100/100 | 50.00 | 35.95 |
| random | 100/100 | 100/100 | 52.00 | 37.74 |
| official_full_sft | 100/100 | 100/100 | 72.00 | 52.09 |
| 论文 Full SFT（表8） | — | — | 72.3 | 50.7 |
| 论文 SFT+ViRL（表3） | — | — | 77.3 | 57.8 |

## chem

| 模型 | 生成 | 已评分 | Exec.Rate* | Tani.Sim. |
|---|---:|---:|---:|---:|
| focus_top | 128/128 | 128/128 | 79.69 | 47.65 |
| focus_bottom | 128/128 | 128/128 | 28.91 | 53.01 |
| random | 128/128 | 128/128 | 81.25 | 49.57 |
| official_full_sft | 128/128 | 128/128 | 89.06 | 58.84 |
| 论文 Full SFT（表8） | — | — | 85.9 | 59.3 |
| 论文 SFT+ViRL（表3） | — | — | 88.3 | 62.6 |

## svg

| 模型 | 生成 | 已评分 | Low-L | High-L | Score |
|---|---:|---:|---:|---:|---:|
| focus_top | 1000/1000 | 1000/1000 | 71.82 | 87.46 | 81.20 |
| focus_bottom | 1000/1000 | 1000/1000 | 71.11 | 86.57 | 80.38 |
| random | 1000/1000 | 1000/1000 | 72.85 | 87.88 | 81.87 |
| official_full_sft | 1000/1000 | 1000/1000 | 83.85 | 94.19 | 90.05 |
| 论文 Full SFT（表8） | — | — | 78.4 | 93.7 | 87.6 |
| 论文 SFT+ViRL（表3） | — | — | 77.1 | 94.1 | 87.3 |

Chart High-L 需要官方外部视觉裁判，目前留空。* ChemDraw 的 Exec.Rate 按生成的 Python 可执行且预测 SMILES 可由 RDKit 解析的比例报告；另保留只检查 SMILES 的逐例得分；Morgan radius=2、2048-bit，非法输出 Tanimoto 记 0。UniSVG 依官方脚本仅对成功转换到 PNG 的样本求均值，逐模型分母保存在 table3.json。低层 Chart 为四项 F1，Web 为四项 block 指标；Web High-L 为官方去文字 CLIP。单次种子结果。

来源：[VinciCoder 论文 §4 和附录 A/B/F](https://arxiv.org/html/2511.00391v3) · [ChartMimic](https://github.com/ChartMimic/ChartMimic) · [Design2Code](https://github.com/NoviScl/Design2Code) · [UniSVG](https://github.com/Ryanlijinke/unisvg.github.io) · [Image2Struct](https://crfm.stanford.edu/helm/image2struct/latest/) · [CoSyn](https://huggingface.co/datasets/allenai/CoSyn-400K)

## 补充：Chart High-L（Poixe gpt-6-luna）

与官方 GPT-4V 不同，不混入论文列。[逐组实时进度与两种分母](luna_chart_high/PROGRESS.md)。只有当前分组全部获得有效裁判结果后才填均值。

| 分组 | 模型 | 可评分数 | 全分母均值 | 仅成功渲染均值 |
|---|---|---:|---:|---:|
| chart600 | focus_top | 520 | 66.22 | 76.41 |
| chart600 | focus_bottom | 519 | 65.77 | 76.03 |
| chart600 | random | 510 | 65.81 | 77.42 |
| chart600 | official_full_sft | 522 | 68.28 | 78.48 |
| chart1800 | focus_top | 1600 | 69.89 | 78.62 |
| chart1800 | focus_bottom | 1618 | 70.54 | 78.48 |
| chart1800 | random | 1589 | 70.25 | 79.58 |
| chart1800 | official_full_sft | 1601 | 72.31 | 81.30 |

[direct_1800 含带日期回显的完整补充结果（与上表严格口径分开）](luna_chart_high/DIRECT1800_SENSITIVITY.md)

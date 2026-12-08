# Perplexity 对照的文献归属

PRISM v5 §4 实验设置把 Perplexity 与 TIVE 均引为 Liu 等，表中分两行列示。Liu 等的《Less is More: High-value Data Selection for Visual Instruction Tuning》表 1 报告 Perplexity 作为比较方法，同时单列 TIVE (ours)。Perplexity 使用样本困惑度，TIVE 使用预热 LoRA 参考模型的任务和实例梯度。见 https://arxiv.org/html/2502.12119v5 和 https://arxiv.org/html/2403.09559 。核对 TIVE 公开仓库 https://github.com/simplelifetime/TIVE/tree/09c2c557af5f014dba5cd6b0c33c84fde8a1fb4a ，其训练与选样脚本未找到独立的 PPL 排序实现。所查论文材料未规定该对照的排序方向和监督掩码。

本机 Qwen 适配的独立步骤是冻结 Qwen3-VL-8B-Instruct，保留图像与原生上下文，对最后一轮 assistant 答案（含结束标记）计算平均交叉熵，逐样本保存 NLL 和 exp(NLL)。原训练候选 ID 与独立 dev 由哈希回溯到公开分片。仅训练候选参与将来的全池排序。项目已有计划默认优先选择高 PPL，但这一选择不能归为论文已验证的排序设置。本次按项目计划选取高 PPL 前 10%，以 record_key 升序打破并列，从相同基座完整训练一轮。

2026-12-06 起，逐分片在真实输入上比较右侧补齐的 SDPA 和独立序列边界的变长因果注意力。每条样本保留原始三轴位置编码、图像和最后一轮答案掩码。BF16 的批处理数值可能略有差异。分片的候选配置须与参考实现核对逐条平均 NLL，绝对差的均值上限为 0.003，最大值上限为 0.035。速度按同一组样本的答案 token/秒复测。每次正式评分配置的起始 rowid 在 SQLite 的 score_profiles 表和 logs/packed_profiles.jsonl 中，试验记录见 logs/packed_trials.jsonl 和 logs/wide_trials.jsonl。已经提交的样本沿用原得分，避免重复评分。

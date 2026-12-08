"""Reviewable execution report, preserving incomplete human acceptance."""
from pathlib import Path
import json
R=Path('/storage/zjs/res/selection_v2');C=Path('/storage/zjs/code/selection_v2')
def main():
 split=json.loads((R/'reports/final_global_split.json').read_text());model=json.loads((R/'reports/independent_model_region_audit.json').read_text());tv=json.loads((R/'reports/training_protocol_validation.json').read_text());sv=json.loads((R/'reports/final_split_validation.json').read_text())
 lines=['# 2026-10-30 可见区域、划分与训练协议执行报告','',
 '两项协议/划分工作已完成并通过验证；真实区域完成48例原图独立模型辅助标注、47例前景重叠诊断，人工像素真值仍为0，不能宣布人工验收通过。本轮CPU任务与GPU调度分开，未启动正式SFT。','',
 '## 1. 可见区域验收','',
 '先查看原图contact sheets并提交原图前景标注，后读取候选relevance比较；标注文件SHA256：`'+model['annotation_sha256']+'`。这是模型辅助的“前景证据”诊断，不是完整绘制真值，也不是人工IoU。1例全页渐变未能可靠分割，保留NA。','',
 '| 来源/任务 | 诊断例数 | 平均前景IoU（非人工IoU） |','|---|---:|---:|']
 for k,v in model['per_stratum'].items():lines.append(f'| {k} | {v["n"]} | {v["mean_foreground_iou"]:.4f} |')
 lines += ['',
 '低值原因已逐例核查：066网页的非白画布被原图启发式错误当作前景；176/175网页和086图标含与画布同色的实际绘制面，原图颜色阈值无法辨认白色绘制层。不能据此认定候选mask错误，也不能为了提高IoU在看过候选后改标并仍称独立验收。模型辅助结果保留原样。','',
 '[原图标注与比较](../visibility/independent_model_review_v1/index.html) · [独立人工标注工具](../visibility/full_pool_audit_200_v4/independent_annotation.html) · [人工提交说明](../annotations/README.md)','',
 '人工提交后自动校验200条状态复核及48条支持样本的独立mask；支持分层均值IoU≥0.90、逐例≥0.80且无未审核/格式冲突时才提升区域门。无标注或明确标记为模型的标注不计入人工。当前区域门保持False。','',
 '## 2. 近重复与划分','',
 f'联合扫描2,311,082条记录、1,980,201张输入图，1,666,094个唯一pHash。半径4的精确汉明搜索采用5块索引（13/13/13/13/12位），通过与独立265项全对照暴力搜索的组件一致性验证。与精确代码/图像组联合得到{split["global_groups"]:,}个全局组，其中跨来源组{split["cross_source_groups"]:,}个。每组只分配到一个集合。','',
 '仅用已保留审核集的167张原图做501组JPEG/缩放扰动验证，半径4覆盖95.81%，半径8覆盖96.61%；325对模型核查为不同内容的样本均未落入半径8。该验证不保证所有近重复均被找出，也未使用benchmark模型结果调整阈值。[开发侧验证](near_audit_calibration.json)。','',
 '外部ChartMimic/Design2Code的pHash半径8候选记录29,924条；连同整个全局关联组保守隔离236,051条。这里的隔离不是“已确认重复”，未删除原始数据。另把既有200条审核及其关联组留作audit_only，避免开发诊断进入正式测试。','',
 '16组成对图像核查：14组内容明显不同或纯色碰撞，1组无信息空白，1组图表布局相似而未确认同源。最大连通组206,747条，已整体隔离；这是当前保守策略的明显数据保留代价。没有把pHash候选比例报告为污染率，也没有在查看测试模型结果后调阈值。','',
 '公开元数据缺少可靠原始项目ID。共享资源URL、任务分片不当成项目标识，所以当前冻结只保证已观测精确/图像相似组互斥，不能证明项目完全互斥。','',
 '| 来源 | 训练候选N | 开发集（符合长度） | 测试集（符合长度） | 10%预算 |','|---|---:|---:|---:|---:|']
 for d,v in split['pools'].items():lines.append(f'| {d} | {v["train_candidate_N"]:,} | {split["eligible_split_counts"][d+"/dev"]:,} | {split["eligible_split_counts"][d+"/test"]:,} | {v["budget_10_percent"]:,} |')
 lines += ['',
 '按稳定组代表的seed42内容hash分配约98/1/1，不拆组强行凑比例。单/少组稀有任务可能没有开发或测试覆盖，对无覆盖任务不报告稳定估计。','',
 '[冻结清单](../../../data/manifests/global_v2/frozen_20261030/manifest.json) · [独立划分验证](final_split_validation.json) · [成对核查](../near_review_16/index.html)','',
 '## 3. 长度、支持与训练协议','',
 '- 统一完整native训练长度≤32,768，552条更长样本仅从共同候选分母排除，原始记录、历史和答案保持完整。正式训练出现长度/编码/OOM错误时终止排查，禁止单臂跳过或补样。',
 '- 单次图像resize到64–1024视觉token，Swift template.max_pixels=None，按实际网格断言，避免双重缩放。',
 '- native消息顺序保留，仅最终assistant回答监督（last_round）；所有方法相同。200条实测，长度/网格差异0，历史全部masked，并验证strict超长报错、不refetch其他样本。',
 '- LoRA r16/alpha32/dropout0.05，语言all-linear，冻结视觉塔与aligner；bf16+SDPA+仅fused linear CE；AdamW lr1e-4、beta=(0.9,0.95)、weight_decay0.1、cosine、warmup_ratio0.03、clip1.0；2epochs；micro1×accum16=全局16；seed42，后续2026/3407。',
 '- 当前资源配置为单张≥47GiB的48GB版4090，每个SFT独占一卡；最多6卡并发。24GB版不宣称已经通过32K。16K/32K合成单次优化器更新仅证明显存初步可行，不是正式模型效果。',
 '- 受控方法的task/modality/common_focus_support/native_scal_support配额一致。无图/不可信映射/不可评分部分使用全部方法完全相同的随机IDs。',
 '- 在focus支持但原生ScalSelect query不能看图的独立分层中，ScalSelect使用Random回退；其他方法仍可按自身排名，分层数量保持一致。显式标为native-causal-with-random-fallback并披露有效排名占比，不移动图片、不换query冒充原方法。',
 '- PRISM/ScalSelect保留精确数值定义；DataTailor资源不足可标pending，近似必须标approx；Self-Filter适配仍需实现验证，不把规则冻结当成方法已完成。',
 '- 最终逐条focus支持IDs仍需全量渲染、有效all/mid评分与真实区域验收后冻结；本轮冻结的是共同规则与长度分母。',
 '- 相同greedy解码/32K新token上限，固定评测分母；模型失败计0，基础设施失败补算，不拿交集缩分母；实际GT可评测清单仍需逐benchmark冻结。','',
 '[训练协议](../../../code/selection_v2/training_protocol_20261030.json) · [支持规则](../../../code/selection_v2/support_policy_20261030.json) · [实际模板验证](training_protocol_validation.json)','',
 '## 当前进入下一阶段的条件','',
 'global_split_frozen=True，training_protocol_frozen=True；visibility_real_200_reviewed=False。需要真实标注者完成独立原图区域标注并导出JSON到annotations/inbox，后台自动执行验收与报告更新。此项是实际标注输入缺失，不是等待重复批准。正式全池排名及10%训练尚未启动。']
 (R/'reports/20261030_acceptance_split_protocol.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

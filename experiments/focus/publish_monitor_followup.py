"""Publish current evidence and remaining gates; no automatic promotion here."""
import json
from pathlib import Path
from runtime import atomic_json
ROOT=Path('/storage/zjs/res/selection_v2');CODE=Path('/storage/zjs/code/selection_v2')
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return default

def main():
 lengths=read(ROOT/'reports/full_pool_length_summary.json');packet=read(ROOT/'reports/region_review_packet.json');protocol=read(CODE/'protocol.json')
 split=read(ROOT/'reports/final_global_split.json',{});sv=read(ROOT/'reports/final_split_validation.json',{});tv=read(ROOT/'reports/training_protocol_validation.json',{})
 model=read(ROOT/'reports/independent_model_region_audit.json',{});human=read(ROOT/'reports/human_region_acceptance.json',{})
 remaining=[g for g,passed in protocol['quality_gates'].items() if not passed]
 result=dict(state='quality_gates_ready_for_full_pool_support_freeze' if not remaining else 'independent_human_region_acceptance_pending',
  length_audit_total=lengths['total'],over_32768=lengths['over_32768'],max_full_tokens=lengths['max_full_tokens'],region_review_priority_examples=packet['priority_examples'],
  independent_model_annotations=model.get('independent_model_annotations',0),model_foreground_iou_samples=model.get('diagnostic_iou_samples',0),human_annotations=human.get('reviewed_human',0),real_region_iou=human.get('human_region_iou'),
  global_split=split.get('state'),split_validation=sv.get('state'),training_protocol_validation=tv.get('state'),pools=split.get('pools'),quality_gates=protocol['quality_gates'],
  autonomous_backend_monitor=True,automatic_chat_wakeup_available=False,formal_scoring_started=False,formal_training_started=False,remaining_quality_gates=remaining,
  source_project_identity_available=False,final_per_record_support_ids_frozen=False,
  next='human original-only review and mask acceptance, then complete full-pool render/score/support IDs before formal subset SFT')
 atomic_json(ROOT/'reports/next_stage_readiness.json',result)
 lines=['# 下一阶段就绪情况','',f'全量 {lengths["total"]:,} 条精确长度审计完成。统一训练上限32K，超过上限552条共同排除于排名分母；保留原始记录，不截断答案。','',
 '## 本轮执行结果','',
 '| 工作 | 状态 |','|---|---|',
 f'| 真实可见区域 | 原图独立模型辅助标注{result["independent_model_annotations"]}例，诊断IoU {result["model_foreground_iou_samples"]}例；人工审核{result["human_annotations"]}/200，尚未验收 |',
 f'| 全局划分 | {split.get("state","pending")}；独立验证{sv.get("state","pending")} |',
 f'| 训练/长度/基线支持规则 | 规则冻结；实际Swift模板验证{tv.get("state","pending")}；逐条support IDs需全池评分后冻结 |','',
 '| 来源 | 训练候选N | 10%预算 |','|---|---:|---:|']
 for d,v in (split.get('pools') or {}).items():lines.append(f'| {d} | {v["train_candidate_N"]:,} | {v["budget_10_percent"]:,} |')
 lines += ['', '近重复按全输入图pHash半径4保守连组；与benchmark半径8以内的候选及整个关联组隔离。此策略会过度连组，最大组206,747条；不将候选数冒充真实污染数。源项目ID未公开，不能声称已经做到项目完全独立。','',
 '当前未通过质量门：'+('、'.join(remaining) if remaining else '无')+'。正式全池排名和10%训练尚未启动。','',
 '[本轮详细报告](20261030_acceptance_split_protocol.md)',
 '[原图盲审与诊断IoU](../visibility/independent_model_review_v1/index.html)',
 '[原图独立人工标注工具](../visibility/full_pool_audit_200_v4/independent_annotation.html)',
 '[人工标注提交说明](../annotations/README.md)',
 '[近重复图像核查](../near_review_16/index.html)',
 '[持续监控状态](../MONITOR.md)','',
 '后台每60秒检查并执行预设衔接和限次恢复；标注JSON放入annotations/inbox后自动排队校验。当前无聊天自动唤醒接口。']
 (ROOT/'reports/next_stage_readiness.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

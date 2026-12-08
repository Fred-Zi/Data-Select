"""Publish measured coverage repairs and outstanding experiment gates."""
import hashlib
import ast
import json
from pathlib import Path
import time
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')
CODE=Path('/storage/zjs/code/selection_v2')


def main():
    read=lambda name:json.loads((ROOT/'reports'/name).read_text())
    contracts=read('training_contract_audit.json')
    assert contracts['state']=='completed' and contracts['total']==2311082
    visibility=read('full_pool_audit_200_v4_review.json')
    comparison=read('visibility_v4_comparison.json')
    tests=read('repair_regressions.json');geometry=read('extended_visibility_truth.json')
    real_context=read('real_context_truth.json');budget=read('image_budget_validation.json')
    lengths=read('diagnostic_lengths.json');cache=read('cached_attention_reuse.json')
    legacy=read('diagnostic_lengths.pre_pixel_budget_fix.json')
    annotation=read('annotation_page_smoke.json')
    literal=read('placeholder_literal_validation.json')
    features=read('native_feature_pilot.json')
    training={k:read(f'training_pilot_{k}_fused.json') for k in ['16384','32768']}
    fused=read('fused_loss_equivalence.json')
    chunked=read('attention_unit_validation.json')
    training_template=read('training_template_audit.json')
    assert all(x['state']=='passed' for x in [comparison,tests,geometry,real_context,budget,annotation])
    assert lengths['failures']==0
    assert not visibility['invariant_violations']
    assert all(t['state']=='passed' for t in [literal,fused,training_template,*training.values()])
    assert features['state']=='completed' and chunked['state']=='passed'
    calibration={k:dict(state=t['state'],allocated_peak_gib=t['peak_gpu_memory_gib'],
         reserved_peak_gib=ast.literal_eval(t['result'])['memory'],synthetic_corpus_samples_used=0,
         optimizer_updates=ast.literal_eval(t['result'])['global_step']) for k,t in training.items()}
    protocol=json.loads((CODE/'protocol.json').read_text())
    snapshot=dict(state='engineering_followup_completed_real_region_acceptance_pending',timestamp=time.time(),
        same_200_input_alignment_preserved=True,visibility=visibility['after'],
        source_contracts={k:v for k,v in contracts.items() if k not in ['by_task','assistant_turn_counts']},
        regression_tests=tests['tests_run'],analytic_geometry_checks=len(geometry['tests']),
        real_context_documents=real_context['documents'],real_context_checks=real_context['tests'],
        legacy_diagnostic_budget_failures=legacy['failures'],corrected_diagnostic_budget_failures=lengths['failures'],
        lengths=dict(total=200,full_8192=lengths['full_8192'],full_16384=lengths['full_16384'],
                     full_over_16384=200-lengths['full_16384'],max_full_tokens=max(r['full_tokens'] for r in lengths['results'])),
        compatible_attention_caches=cache['total'],isolated_legacy_caches=len(cache['rejected_for_grid_or_budget']),
        native_placeholder_repair={k:v for k,v in literal.items() if k!='results'},
        native_feature_pilot={k:v for k,v in features.items() if k!='results'},
        long_context_calibration=calibration,fused_loss_validation=fused,
        training_template={k:v for k,v in training_template.items() if k!='results'},
        quality_gates=protocol['quality_gates'],formal_training_started=False,
        real_region_iou=None,independent_original_region_annotations_created=0)
    atomic_json(ROOT/'reports/coverage_followup.json',snapshot)
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob('*.py'))}
    atomic_json(ROOT/'reports/coverage_followup_code_manifest.json',dict(timestamp=time.time(),files=files,
        protocol_sha256=hashlib.sha256((CODE/'protocol.json').read_bytes()).hexdigest()))
    policy=dict(state='rules_fixed_final_ids_pending_full_pool_scoring',scope='all_controlled_methods',
        strata=['source','task','modality','common_focus_support'],fraction=0.1,common_random_seed=42,
        score_requirements=['verified_native_input_message_contract','all_input_images_reliably_mapped',
          'verified_input_render_alignment','verified_visible_paint_contract','verified_actual_processor_grid_and_budget',
          'all_and_mid_scores_finite_on_the_same_samples','task_specific_real_region_quality_acceptance'],
        unsupported_focus_value=None,unsupported_sample_policy='same stratified seeded random IDs across all controlled methods',
        no_source_answer_rewrites=True,no_zero_scores_for_unsupported=True,
        infrastructure_or_timeout_policy='bounded retry and separate status; never interpreted as source invalidity',
        final_training_eligibility_requires=['complete_native_contract_audit','exact_length_policy','global_group_split_freeze'],
        native_scal_causal_order_policy='record unsupported explicitly; never reorder input or substitute query silently',
        baseline_specific_support_policy_frozen=False,
        annotation_requirement='Independent original-image annotations; model triage and injected sentinels are not human original-object ground truth')
    atomic_json(CODE/'support_policy.json',policy)
    lines=['# 可评分覆盖率与区域核验推进结果','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
      '## 已查清的未通过原因','',
      '- Janus SVG全量19,992条均无输入图；demo中109,820条无图、109,732条有图；chart中181,564条无图、100,001条有图。无图任务不是focus渲染失败。',
      '- 本轮Janus demo有图14条均依赖活动脚本；chart有图3条中1条源代码错误、2条原生导出尺寸不同。保持NA和共同支路，不通过改写代码或缩放强行匹配。',
      '- 200条是固定任务配额的诊断样本；48/200不能作为全量可评分率估计。',
      '', '## 修复与复核','',
      '- 修复CairoSVG `<use>`实例的透明度抑制失效；按实例截断绘制，保留共享模板及其他引用实例。',
      '- 补充HTML伪元素、阴影和outline绘制；对齐预检后才执行逐元素差分，避免在明显不匹配图表上超时。',
      '- 图片就绪等待覆盖原生懒加载；重绘不稳定单列，不能误记为原始代码错误。',
      f'- 同200条中原有48条对齐结果全部保留，渲染基线逐像素一致，超时从1降至0。修正了{len(comparison["changed_masks"])}条真实页面的可见掩码。',
      f'- {tests["tests_run"]}项回归、{len(geometry["tests"])}项三种生产渲染器的解析几何检查、{real_context["documents"]}份真实文档副本中的{real_context["tests"]}项已知图形干预检查通过。后两者不是原始对象人工标注。',
      '', '## 像素预算与长序列','',
      f'- 发现当前Transformers忽略松散的`max_pixels`参数：旧诊断200条中{legacy["failures"]}条实际图像网格超过预算。已改为`image_processor.size`，并直接验证每次实际网格。新200条全部通过预算检查。',
      f'- 旧24份attention缓存中{cache["total"]}份网格和prefill与新预算完全一致；{len(cache["rejected_for_grid_or_budget"])}份旧缓存隔离。重算后当前{visibility["after"]["scored_diagnostics"]}条可对齐样例均已有新预算诊断。',
      f'- 完整模板长度：{lengths["full_8192"]}/200在8192以内，{lengths["full_16384"]}/200在16384以内；最长{snapshot["lengths"]["max_full_tokens"]}。这是诊断集而非全量长度比例。',
      '- 原生全logits交叉熵在16K显存不足；只替换融合线性层交叉熵，保留原生RoPE、RMSNorm及注意力。已对照损失、梯度、监督token位移及累积批次分母。',
      f'- 16K与32K合成校准均完成1次优化器更新；峰值reserved分别{calibration["16384"]["reserved_peak_gib"]:.2f}/{calibration["32768"]["reserved_peak_gib"]:.2f}GiB。本机使用48GB版4090，不外推为24GB卡可运行；不使用Janus/Vinci样本，不是正式SFT。',
      f'- 实际Swift训练模板核对{training_template["counted"]}/200条，图像网格不一致{len(training_template["grid_mismatches"])}条；16384内{training_template["within_16384"]}/200，32768内{training_template["within_32768"]}/200。使用单次resize及明确的64–1024视觉token预算。',
      '', '## 全量消息与图像合同','',
      f'- {contracts["total"]:,}条已全量检查；原生合同通过{contracts["valid_native_contracts"]:,}条，需核查或不支持{contracts["invalid_or_unsupported_contracts"]:,}条，原因：{contracts["reasons"]}。这还不是最终训练有效N。',
      f'- 原102条占位符异常均为51对demo文本/图文样本里的SVG标签字面量；修复绑定规则后保留{literal["literal_tags_preserved"]}处字面`<image>`，不删数据、不改答案。新规则重新扫描全部182个源分片；修复前索引和报告另存。',
      '- 审计索引单独保存；原始数据和最终答案保持不变。SQLite读写冲突后改为WAL并从检查点恢复，失败历史保留。',
      '', '## 公开基线的原生消息适配','',
      f'- 跨两来源7个任务的{features["total"]}条有图试提取：PRISM {features["extracted"]["prism"]}/{features["total"]}，ScalSelect {features["extracted"]["scal"]}/{features["total"]}；6条Janus网页样本没有位于图后的用户文字query，因causal mask无法得到原生instruction→vision attention。样本顺序不改，unsupported单列。',
      '- instruction queries已分块提取，避免构造整段指令与全序列的巨大注意力矩阵；130个queries跨17一组的边界与完整eager attention核对通过。',
      '- 原生ScalSelect支持域与Focus支持域不相同；需先明确基线额外不支持的共同支路和单列诊断，尚未冻结正式基线支持策略。',
      '', '## 仍待完成','',
      '- 真实原图的独立像素区域标注与宏平均IoU验收仍未完成。24例模型目视排查、解析真值和人工绘制图形干预分别披露，不冒充人工区域真值。',
      '- 近重复候选确认、项目来源归组、全量精确长度策略、最终划分和全量支持清单尚未冻结。',
      '- GPU提取/合成校准按空闲卡调度；正式全量focus排名及10%训练保持未启动。',
      '', '[最新区域画廊](../visibility/full_pool_audit_200_v4/index.html)',
      '[原图独立标注工具](../visibility/full_pool_audit_200_v4/independent_annotation.html)',
      '[覆盖率逐条原因](coverage_diagnosis.md)',
      '[实时执行状态](../STATUS.md)']
    (ROOT/'reports/coverage_followup.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in snapshot.items() if k not in ['source_contracts','quality_gates']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

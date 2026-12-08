"""Read actual on-disk job and quality-gate state, without importing CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def read(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    while True:
        jobs=[]
        for path in sorted((ROOT/'runs/status').glob('*.json')):
            status=read(path)
            if status is None:continue
            if status['state']=='running' and not Path('/proc/'+str(status['pid'])).exists():
                status=dict(status,state='process_exited_status_pending_reconciliation')
            jobs.append(status)
        protocol=read('/storage/zjs/code/selection_v2/protocol.json')
        resource=read(ROOT/'runs/resource_status.json')
        vinci=read(ROOT/'reports/vinci_audit.json')
        janus=read(ROOT/'reports/janus_audit_incremental.json') or read(ROOT/'reports/janus_audit.json')
        downloads=read(ROOT/'reports/janus_download.json')
        visibility=read(ROOT/'reports/visibility_repair.json')
        recovery=read(ROOT/'reports/vinci_range_recovery.json') or read(ROOT/'reports/vinci_recovery.json')
        duplicates=read(ROOT/'reports/global_exact_audit.json')
        latest_visibility=read(ROOT/'reports/full_pool_audit_200_v4_review.json')
        lengths=read(ROOT/'reports/diagnostic_lengths.json')
        training_contracts=read(ROOT/'reports/training_contract_audit.json')
        cached_attention=read(ROOT/'reports/cached_attention_reuse.json')
        full_lengths=read(ROOT/'reports/full_pool_lengths.json')
        # Progress checkpoints are separate JSON files: never scan a live
        # writer's SQLite database merely to render status.
        length_checkpoints={}
        for path in Path('/storage/zjs/data/manifests/lengths_v2').glob('*/*.progress.json'):
            progress=read(path)
            if progress:length_checkpoints[progress['source']]=progress['rows']
        for path in Path('/storage/zjs/data/manifests/lengths_v2').glob('*/*.complete.json'):
            progress=read(path)
            if progress:length_checkpoints[progress['source']]=progress['rows']
        if length_checkpoints:
            full_lengths=dict(full_lengths or dict(state='running',completed_sources=0,total_sources=182),
                              checkpointed_rows=sum(length_checkpoints.values()))
        native_features=read(ROOT/'reports/native_feature_pilot.json')
        training_template=read(ROOT/'reports/training_template_audit.json')
        monitor_status=read(ROOT/'reports/monitor_status.json')
        readiness=read(ROOT/'reports/next_stage_readiness.json') or {}
        training_calibration={n:read(ROOT/f'reports/training_pilot_{n}_fused.json') for n in ['16384','32768']}
        snapshot=dict(timestamp=time.time(),jobs=jobs,resource=resource,
                      protocol=protocol,vinci_audit=vinci,janus_audit=janus,janus_download=downloads,
                      visibility_repair=None if visibility is None else {k:v for k,v in visibility.items() if k!='results'},
                      vinci_recovery=recovery,global_exact_audit=duplicates,
                      latest_visibility=None if latest_visibility is None else {k:v for k,v in latest_visibility.items() if k!='results'},
                      diagnostic_lengths=None if lengths is None else {k:v for k,v in lengths.items() if k!='results'},
                      training_contracts=training_contracts,
                      full_pool_lengths=None if full_lengths is None else {k:v for k,v in full_lengths.items() if k!='source_summaries'},
                      native_features=None if native_features is None else {k:v for k,v in native_features.items() if k!='results'},
                      training_template=None if training_template is None else {k:v for k,v in training_template.items() if k!='results'},
                      monitor=monitor_status,
                      readiness=readiness,
                      training_calibration=training_calibration,
                      cached_attention=None if cached_attention is None else {k:v for k,v in cached_attention.items() if k!='results'})
        atomic_json(ROOT/'STATUS.json',snapshot)
        rows=['# 全量数据选择实验执行状态','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
              '已获用户批准：P0–P4；最多同时使用6张空闲4090。CPU任务禁用CUDA。','']
        if readiness.get('global_split'):
            rows += [f'最新：全局划分验证 {readiness.get("split_validation")}；训练协议验证 {readiness.get("training_protocol_validation")}；人工区域复核 {readiness.get("human_annotations",0)}/200。',
                     f'原图独立模型辅助标注 {readiness.get("independent_model_annotations",0)} 例，前景诊断IoU {readiness.get("model_foreground_iou_samples",0)} 例；不是人工像素真值。',
                     f'训练候选及10%预算：{readiness.get("pools")}。',
                     '[本轮执行报告](reports/20261030_acceptance_split_protocol.md)',
                     '[人工标注提交说明](annotations/README.md)','']
        rows += ['| 任务 | 类型 | 状态 | GPU |','|---|---|---|---|']
        for j in jobs:
            rows.append(f'| {j["id"]} | {j["kind"]} | {j["state"]} | {j.get("gpu_indices",[])} |')
        rows+=['','质量门：','']+[f'- {key}: {value}' for key,value in protocol['quality_gates'].items()]
        if latest_visibility:
            rows+=['',f'最新同200条审核（v4）：{latest_visibility["after"]}；真实独立IoU尚未验收。',
                   '[最新区域可视化](visibility/full_pool_audit_200_v4/index.html)',
                   '[原图独立标注页面](visibility/full_pool_audit_200_v4/independent_annotation.html)']
        if lengths and lengths.get('state')=='completed':
            rows += ['',f'修正像素预算后的200条长度校准：8192内 {lengths.get("full_8192")}/200；16384内 {lengths.get("full_16384")}/200；失败 {lengths.get("failures")}。这是分层诊断集，不外推全量比例。']
        if cached_attention:
            rows += ['',f'符合实际网格和像素预算的旧attention缓存：{cached_attention.get("total")}；隔离待重算 {len(cached_attention.get("rejected_for_grid_or_budget",[]))}。']
        if training_contracts:
            rows += ['',f'全量原生消息合同审计：{training_contracts.get("state")}；{training_contracts.get("total",training_contracts.get("completed_rows",0))} 条；共同长度与候选分母见本轮执行报告。']
            if training_contracts.get('state')=='completed':
                rows += [f'原生合同通过 {training_contracts.get("valid_native_contracts")}；未通过 {training_contracts.get("invalid_or_unsupported_contracts")}。102条字面SVG标签误报已修复，原始答案保持不变。']
        if full_lengths:
            rows += ['',f'全量精确长度审计：{full_lengths.get("state")}；已完成分片 {full_lengths.get("completed_sources")}/{full_lengths.get("total_sources")}，已检查点保存 {full_lengths.get("checkpointed_rows",full_lengths.get("completed_rows",0))}/2311082 行。读取已审计尺寸计算网格，不重复解码原图；未截断或删样本。']
        if native_features:
            rows += ['',f'两来源原生消息特征试提取：{native_features.get("total")}条；{native_features.get("extracted")}。ScalSelect原生query无法看到后续图像时明确记unsupported；受控回退规则已冻结，逐条最终支持IDs待全池评分。']
        if all(t and t.get('state')=='passed' for t in training_calibration.values()):
            rows += ['', '16K/32K合成上下文均完成一次LoRA优化器更新（48GB版4090）；不是正式SFT。融合损失与监督位移/累积分母已核对。']
        if training_template and training_template.get('state')=='passed':
            rows += [f'实际Swift训练模板：{training_template.get("counted")}/200通过，网格差异{len(training_template.get("grid_mismatches",[]))}，长度差异分布{training_template.get("length_deltas")}。']
        if resource:
            rows += ['',f'当前运行：{resource.get("active",[])}；排队：{resource.get("pending",[])}。']
        if monitor_status:
            rows += ['',f'持续监控：每{monitor_status.get("interval_seconds")}秒检查；当前待处理项 {len(monitor_status.get("findings",[]))}。',
                     '[监控及本地提醒](MONITOR.md)', '[下一阶段就绪情况](reports/next_stage_readiness.md)',
                     '后台恢复与预设衔接已启用；当前环境无聊天自动唤醒接口。']
        rows+=['',f'Vinci已完成审计：{vinci.get("completed_rows",0) if vinci else 0} 行；{vinci.get("completed_files",0) if vinci else 0}/160分片。',
               f'Janus全量下载状态：{downloads.get("state") if downloads else "pending"}。',
               '', '[示例诊断](visibility/examples/index.html)', '',
               '先完成样例/可见区域审核、全局去重和固定划分，再启动正式全量评分与训练。历史失败尝试保留日志；失败不代表质量门通过。']
        if visibility:
            rows+=['',f'同200条区域修复：{visibility["before"]} → {visibility["after"]}。',
                   '像素对齐与可见性契约分别核验；脚本画布、缺失资源、无图及映射失败保持NA，不混入bottom。',
                   '[修复审核画廊](visibility/real_audit_200_v2/index.html)',
                   '真实独立人工区域IoU仍待完成，不以自动截图或模型辅助前景诊断代替人工像素真值。']
        if recovery:rows+=['',f'Vinci短分片补齐：{recovery.get("state")}；替换分片恢复记录 {recovery.get("restored_rows",recovery.get("recovered_images","-"))}。']
        if duplicates:rows+=['',f'历史精确去重快照：{duplicates.get("state")}；已由本轮全输入图近重复分组与冻结划分补充。来源项目ID未公开，不能声称项目完全互斥。']
        (ROOT/'STATUS.md').write_text('\n'.join(rows)+'\n')
        if not args.watch:break
        time.sleep(30)


if __name__=='__main__':main()

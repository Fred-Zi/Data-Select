"""Publish concrete repair results and the limits of completed checks."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from runtime import atomic_json

ROOT=Path('/storage/zjs');REPORTS=ROOT/'res/selection_v2/reports'


def load(name):return json.loads((REPORTS/name).read_text())


def main():
    repair=load('visibility_repair.json');recovery=load('vinci_range_recovery.json')
    exact=load('global_exact_audit.json');near=load('benchmark_near_audit.json');tests=load('repair_regressions.json')
    assert repair['total']==200 and repair['same_200_ids'] and not repair['invariant_violations']
    assert tests['state']=='passed' and recovery['state']=='restored_from_pinned_ranges_verified'
    assert recovery['existing_prefix_verified'] and recovery['adjacent_boundaries_verified']
    assert exact['rows']=={'janus':803101,'vinci':1507981}
    db=sqlite3.connect(exact['database'])
    assert db.execute('SELECT count(*) FROM samples').fetchone()[0]==2311082
    assert db.execute('SELECT count(*) FROM (SELECT group_id FROM samples GROUP BY group_id HAVING count(DISTINCT provisional_split)>1)').fetchone()[0]==0
    assert db.execute('SELECT count(*) FROM benchmark_hits h JOIN samples s ON s.id=h.id WHERE s.provisional_split!="benchmark_quarantine"').fetchone()[0]==0
    assert db.execute('SELECT count(*) FROM samples WHERE source_partition IS NULL').fetchone()[0]==0
    db.close()
    code=ROOT/'code/selection_v2';fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob('*.py'))}
    atomic_json(REPORTS/'repair_code_manifest.json',dict(timestamp=time.time(),files=fingerprints,
                protocol_sha256=hashlib.sha256((code/'protocol.json').read_bytes()).hexdigest()))
    lines=['# 当前问题处理结果','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'','## 可见区域与渲染','',
           f'- 同一批200个ID；像素对齐 {repair["before"]["aligned"]} → {repair["after"]["pixel_aligned"]}。',
           f'- 新增可见性契约检查后，{repair["after"]["scoring_eligible"]} 条可评分；其余保留NA与原因。',
           f'- 渲染失败 {repair["before"]["render_failed"]} → {repair["after"]["render_failed"]}；剩余为原始Python答案缩进错误。',
           '- 修复HTML内嵌SVG误分类、show/save时图表快照、tight导出的精确裁剪、重复DOM ID的mask别名、微量栅格漂移与截图重试。',
           '- 网页编辑仅使用输入代码；placehold.co图片缓存并锁定SHA256；活动脚本和未经验证的资源保持共同支路。',
           '- 恢复原始消息角色和图像位置，attention仍使用完整、不含最终答案的prefill。',
           f'- 通过 {tests["tests_run"]} 项回归；合成透明/裁剪/遮挡/重复ID检查通过。',
           '', '## 全量数据完整性','',
           f'- Vinci第36号本地分片从 {recovery["old_rows"]} 条补齐为 {recovery["restored_rows"]} 条，新增 {recovery["added_rows"]} 条；原文件保留。',
           '- 固定官方revision的数据页逐段恢复；已有前缀及左右邻接记录的文本和图像字节全部一致。替换Arrow另存并记录SHA256；未声称完成远程13GB整文件SHA256。',
           '- Vinci重新入库共1,507,981条；Janus共803,101条，联合索引共2,311,082条。',
           f'- 精确关系归组 {exact["groups"]:,} 组，其中跨来源组 {exact["cross_source_groups"]:,}。归组不等于删除同图不同指令的训练记录。',
           '- 已核验每组只属于一个暂定划分；benchmark命中组均被隔离。精确pHash碰撞仍只是保守候选，不宣称都是污染。',
           f'- benchmark近似图像候选筛查：{near["candidates_by_radius"]}（按唯一pHash统计；距离0/2/4/8一起披露）。',
           '', '## 尚未宣称完成','',
           '- 真实独立区域标注与IoU/95%准确性验收仍未完成；不由自动截图或本次目视示例代替。',
           '- 非零距离近重复、可得的项目谱系、训练长度与共同合法性清理、最终划分尚待冻结。',
           '- 质量门保持关闭；正式全量focus排名、10%子集训练尚未启动。',
           '', '[同200条修复画廊](/storage/zjs/res/selection_v2/visibility/real_audit_200_v2/index.html)',
           '[逐条修复报告](/storage/zjs/res/selection_v2/reports/visibility_repair.json)','']
    (REPORTS/'current_problem_fixes.md').write_text('\n'.join(lines))
    atomic_json(REPORTS/'current_problem_fixes.json',dict(state='engineering_repairs_completed_quality_gates_pending',
                visibility=repair['after'],data_rows=exact['rows'],tests=tests,
                integrity_checks=dict(row_count=True,group_split_consistency=True,benchmark_quarantine=True,source_partitions=True),
                formal_training_started=False,report=str(REPORTS/'current_problem_fixes.md')))
    print('repair_results_published',flush=True)


if __name__=='__main__':main()

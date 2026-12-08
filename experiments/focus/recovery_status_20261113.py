"""Live CPU-only status for checkpoint recovery and the new VFL protocol."""
import argparse
from collections import Counter
from pathlib import Path
import json
import time
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')
FOCUS=ROOT/'focus_mid17_20_20261113'
VFL=ROOT/'layers/vfl_size_20261113b'


def read(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}


def update():
    runtime=read(ROOT/'runs/resource_status.json');rows=partial=0;producers=[]
    for i in range(2):
        progress=read(FOCUS/'progress'/f'render{i}.json');current=read(FOCUS/'progress'/f'current{i}.json')
        # current and completed chunk checkpoints may straddle an atomic publication.
        completed=max(progress.get('rows',0),current.get('completed_chunks_rows',0))
        checkpointed=current.get('partial_journal_rows',0)
        if progress.get('state')=='completed':checkpointed=0
        rows+=completed;partial+=checkpointed
        producers.append(dict(producer=i,completed_rows=completed,partial_rows=checkpointed,
            state=progress.get('state','starting'),current=current))
    train={arm:read(ROOT/'runs/status'/f'850_train_vinci_focus_r3_{arm}_mid17_20.json').get('state','waiting_for_full_selection') for arm in ['top','bottom']}
    generated=list((VFL/'pilot/generations').glob('*/*.json'))
    evaluations=[read(p) for p in (VFL/'pilot/evaluations').glob('*/*.json') if not p.name.endswith('.render.json')]
    diagnostics={task:dict(evaluated=sum(r.get('task')==task for r in evaluations),
        complete_valid=sum(r.get('task')==task and r.get('complete_valid_output',False) for r in evaluations)) for task in ['chart','web']}
    quad=read(VFL/'initial_matched_quad/checks.json').get('checks',[])
    priority=read(VFL/'priority_transition.json')
    paused=any(read(ROOT/'runs/status'/f'800_midfocus_r3_window{i}.json').get('state')=='paused_for_vfl' for i in range(2))
    layers=read(VFL/'dev_frozen.json').get('generation_layers',{})
    phases={}
    for split in ['dev','test']:
        pairs=read(VFL/f'{split}_manifest.json').get('pairs',[])
        phases[split]=dict(generated=len(list((VFL/split/'generations').glob('*/*.json'))),
            expected=sum(2*len(layers.get(p['task'],[])) for p in pairs),
            evaluated=len([p for p in (VFL/split/'evaluations').glob('*/*.json') if not p.name.endswith('.render.json')]),
            scan_directions=len(list((VFL/split/'scan').glob('*.json'))))
    info=dict(timestamp=time.time(),active=runtime.get('active'),disk_free_gib=runtime.get('disk_free_gib'),
        focus=dict(pool=1328840,completed_chunk_rows=rows,partial_journal_rows=partial,completed_fraction=rows/1328840,
            reused_rows=768095,reused_scores=227619,producers=producers,training=train,paused_for_vfl=paused,
            protocol=str(FOCUS/'protocol.json'),scheduling_protocol=str(FOCUS/'scheduling_protocol.json')),
        vfl=dict(controls=read(VFL/'controls.json').get('state','pending'),generated=len(generated),evaluated=len(evaluations),
            initial_matched_quad_valid=sum(c.get('complete_valid',False) for c in quad),phases=phases,
            priority_enabled=bool(priority),priority_gpu_workers=priority.get('gpu_workers'),
            valid=sum(r.get('complete_valid_output',False) for r in evaluations),domain_diagnostics=diagnostics,
            pilot_gate=read(VFL/'pilot_results.json').get('state','pending'),protocol=str(VFL/'protocol.json')))
    atomic_json(ROOT/'reports/recovery_20261113.json',info)
    lines=['# 2026-11-13 恢复执行状态','',time.strftime('%Y-%m-%d %H:%M:%S %Z'),'',
        f'VFL优先执行：{bool(priority)}；Vinci因优先级暂缓：{paused}。VFL最终报告完成后由200_resume_vinci_after_vfl自动恢复原断点。',
        f'Vinci：完整分块已处理 {rows:,}/1,328,840（{rows/1328840:.2%}）；另有逐行断点约 {partial:,} 条（发布边界可能瞬时重叠，不并入百分比）。',
        '已复用768,095条CPU结果和227,619条有效GPU分数；新增两路CPU队列，每路8个工作进程、8个交错分块，避免少数慢图阻塞整批。',
        '连续两次420秒样本预算耗尽时保留原始记录，标为不可评分NA；内存、磁盘、浏览器基础设施错误仍终止。NA在两臂使用同一随机支路，绝不记focus=0。',
        '这是独立v3支持策略扩展，旧协议与失败记录保留；像素对齐阈值、Focus公式、数据池与训练协议不变。','',
        f'LoRA：top={train["top"]}；bottom={train["bottom"]}。每臂132,884条；完整池评分、选择和数据验证通过后自动启动。',
        '训练参数与已完成Random10的argv AST一致；2 epochs、32K、seed42、LoRA r16/alpha32。','',
        f'VFL新版：控制检查 {info["vfl"]["controls"]}；pilot已生成 {len(generated)}/192，已评估 {len(evaluations)}，完整可渲染 {info["vfl"]["valid"]}。',
        f'分域诊断：{diagnostics}。完整pilot验收：{info["vfl"]["pilot_gate"]}。这些实时部分输出不构成最终层功能结论。',
        f'首个样本baseline/L6/L18/L30四组完整且可渲染 {info["vfl"]["initial_matched_quad_valid"]}/4；只是初步执行验证，不代表语义等价或完整pilot通过。',
        f'正式阶段实时进度：{phases}。优先调度注册6路GPU工作进程，CPU评测单独使用4路；实际GPU并发取决于空闲卡数量，仍最多6张。',
        '旧版pilot109/192完整可渲染；首个简化提示词修复版诊断19条中7条通过，已保留并停止。当前版本统一要求逐文字绘制刻度标签，避免无效tick-label数组。没有修补生成代码。',
        '当前版本重新运行36层控制、全部192条pilot、dev扫描与完整生成；复用384对参考图及原dev/test划分，不复用旧层结论。',
        'pilot全体及chart/web各域完整可渲染率须达到75%，再进入dev；dev选层冻结后才运行test。','',
        f'当前项目活动任务：{runtime.get("active",[])}。磁盘空闲 {runtime.get("disk_free_gib")} GiB，保留20 GiB；最多6张空闲4090，CPU禁用CUDA。','',
        f'[Vinci协议]({FOCUS}/protocol.json) · [分块调度协议]({FOCUS}/scheduling_protocol.json) · [VFL协议]({VFL}/protocol.json)',
        f'[Vinci真实三域预检]({FOCUS}/cpu_preflight_validation.json) · [恢复测试]({FOCUS}/recovery_tests.json)','']
    (ROOT/'reports/recovery_20261113.md').write_text('\n'.join(lines)+'\n')
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        update()
        if not args.watch:break
        time.sleep(60)

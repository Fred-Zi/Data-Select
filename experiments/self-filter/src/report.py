import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone, timedelta
from public_data import atomic

def read(p):
    p=Path(p)
    return json.loads(p.read_bytes()) if p.is_file() else {}

info=["# Self-Filter 本机进度","",datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
      "", "单卡 A100 PCIe 40GB。模型为 Qwen3-VL-8B-Instruct，数据来自锁定的公开训练快照。split 为本次独立重建 public-qwen3vl-v1，跨机清单尚未核对。",
      "", "## 各阶段实测", "", "| 数据池 | 候选 | CLIP 可评分 | 已选 / 回退 | 评分器更新 | 最终 SFT 更新 | Adapter 重载 | dev token NLL（base → adapter） |",
      "|---|---:|---:|---|---:|---:|---|---|"]
for pool in ("janus","vinci"):
    for n in (40,1000,10000):
        m=Path(f"manifests/{pool}/{n}.jsonl")
        rec=[json.loads(x) for x in m.open()] if m.exists() else []
        counts=Counter(r["support_reason"] or "supported" for r in rec)
        sel=read(f"selected_ids/{pool}_{n}.json")
        def steps(phase,tier=n):
            p=Path(f"adapters/{pool}/{tier}/{phase}/steps.jsonl")
            return sum(1 for _ in p.open()) if p.exists() else 0
        evaluation=read(f"adapters/{pool}/{n}/sft/eval/summary.json")
        reload=read(f"adapters/{pool}/{n}/sft/eval/reload.json")
        base=read(f"logs/dev_base/{pool}/summary.json")
        metric="待测" if not evaluation else f"{base['token_nll']:.5f} → {evaluation['token_nll']:.5f}（{evaluation['dev_n']} 条，{evaluation['gt_tokens']} tokens）"
        chosen=f"{sel['K']} / {len(sel['fallback'])}" if sel else "待选"
        info.append(f"| {pool} | {len(rec) if rec else '待冻结'}（目标 {n}） | {counts['supported']} | {chosen} | {steps('joint') if n!=10000 else '复用本池 1k 排名器'} | {steps('sft') if n!=10000 else '仅测选样吞吐'} | {'已核对' if reload else '—'} | {metric} |")
info+=["","## 方法与证据","",
 "• 排名器为官方 CLIP 分支的 Qwen/LoRA 适配。CLIP 图、文特征各 768 维，分别 L2 归一化再拼接。原编码文本同时含 user 问题与 assistant 回答，最多 77 token。Qwen 独立编码完整原生消息。",
 "• Stage 1 在逻辑 batch 16 上做 softmax，权重用于 token 总和归一化的监督损失。单卡逐条反传，分开传播模型与评分器的梯度。40 档为三次更新 smoke。1k 档按可评分候选训练三轮，10k 吞吐档使用同池 1k 排名器。",
 "• 官方近邻为余弦相似度、k=10、gamma=1，按当前难度最高者贪心选取，惩罚后更新后续排序；不足 10 个剩余邻居时显式缩小 k。相同分数以稳定 ID 决胜。NA 与 hash 回退分开记录。40 档同时做逐邻居参考计算。",
 "• 公共语料的每条样本带源分片、行号、哈希、原始消息。Vinci 只扫描列入 gather.py 的 8 个文件，Janus 扫描 9 个指定分片的确定性行组。分组结合任务、文本前缀模板以及图像/规范化答案的重复关联。未知真实模板血缘无法保证完全隔离。缺图或多图标注不适用于单图 CLIP 分支。",
 "• 实际目标上下文上限 32768，每条保留完整 GT 并单独记录实际长度。loss 监督包含最后一轮 assistant 的结束标记。冻结视觉模块，语言侧 LoRA rank=16。峰值显存和实际最大训练长度见各阶段 done.json 与 logs/*.resource.json。",
 "• 路径：manifests/lock.json、source_lock.json、environment.lock、configs/protocol.json、logs/input_validation.json、scores/*.jsonl、selected_ids/*.json、adapters/{pool}/{规模}/{joint,sft}/、logs/controller.log。逐样本分数与选中序号由 record_key 关联。",
 "• 全训练池排名、百万级训练和官方基准尚未执行。dev token NLL 是本次划分上的本地诊断。"]
boundary=Counter()
files=list(Path("logs/boundaries").glob("*.json"))
for f in files:
    boundary.update(read(f).get("image_count_assistant_turns",{}))
if files:
    info.extend(["",f"已按公开 parquet 的原生角色列和图像路径列核对 {len(files)} 个 Janus 分片、{sum(boundary.values())} 行。以下计数以（图像数，assistant 轮数）为键。", "", str(dict(boundary))])
atomic("baseline_status.md",("\n".join(info)+"\n").encode())

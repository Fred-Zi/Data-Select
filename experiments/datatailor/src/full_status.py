"""Summarise committed work without opening a new CUDA context."""
import datetime
import json
import os
import shutil
import sqlite3
from pathlib import Path
from full_io import PROD
from records import write

def saved(name, default=None):
    p = PROD / name
    return json.loads(p.read_text()) if p.exists() else default

def run():
    root = PROD
    db = root / "state/corpus.sqlite"
    raw = saved("manifests/footer-summary.json", [])
    total = sum(x["rows"] for x in raw)
    cfg = saved("configs/run.json", {})
    stage = root / "state/active-stage"
    phase = stage.read_text().strip() if stage.exists() else "setup"
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    p = saved("manifests/population.json", {})
    picked = saved("manifests/selection-summary.json", {})
    trained = saved("state/trained.json", {})
    dev = saved("state/verified.json", {})
    base = saved("logs/base-dev.json", {})
    steps = saved("state/train-progress.json", {})
    census_rows, completed, features = 0, 0, 0
    if db.exists():
        cx = sqlite3.connect(f"file:{db}?mode=ro", uri=True,timeout=20)
        try:
            tables = {r[0] for r in cx.execute("select name from sqlite_master where type='table'")}
            if "cursor" in tables:
                census_rows, completed = cx.execute("select coalesce(sum(next_row),0),coalesce(sum(complete),0) from cursor").fetchone()
            if "feats" in tables:
                features = cx.execute("select count(*) from feats").fetchone()[0]
        finally:
            cx.close()
    flags = root / "state/needs-attention"
    failure = flags.read_text().strip() if flags.exists() else None
    plan = "两来源各按比例分配，最大余数法对齐总数。" if cfg.get("quota")=="by-source" else "两来源的任务共同竞争名额。"
    tally = f"- 两份公开快照共 {len(raw):,} 个分片、{total:,} 行。已逐行检查 {census_rows:,} 行，完整检查 {completed:,} 个分片。"
    if not raw:
        fixture = saved("state/census.done", {})
        tally = f"- 该次运行使用了 {fixture.get('rows',0):,} 条已验证图像的真实样本，用于检验混合筛选和训练。"
    lines = ["# DataTailor 视觉数据联合训练", "", f"更新于 {now}。运行目录为 `{root}`。", "",
             f"- 当前阶段为 `{phase}`。" + (f" 重试后需要处理 `{failure}`。" if failure else ""),
             tally,
             "- 入池条件要求图像可以解码、图文对应、最后一轮助理有监督且完整上下文不超过 32,768 tokens。跨来源合并模板、图片及代码重复组，使开发集与训练集隔离。",
             f"- 抽取比例为 10%。{plan}各来源内部按任务样本数和平均 τ² 分配。仅在最终合格训练池冻结后发布 N、K。",
             "- 使用 DataTailor 的信息量、唯一性和代表性。Qwen 最后一层 decoder 输出位于最终 RMSNorm 之前。全 token 谱求信息量，最后 token 向量用于聚类。Ward 和组内成对距离精确计算。零距离唯一性取 0，无同任务邻簇的代表性倍率取 1，分数并列按稳定样本 ID 排序。",
             f"- 已提交 {features:,} 条训练侧特征。",
             "- 从同一 Qwen3-VL-8B-Instruct 基座训练一份混合 LoRA。BF16，语言侧 all-linear，rank 16，alpha 32，dropout 0.05，视觉塔与 merger 冻结。每个完整更新含 16 条，只监督最后助理回复及其结束符。loss 先按每条回复的监督 token 取均值，再对本次更新的样本取均值。"]
    if p:
        lines.append(f"- 已冻结 N={p['N']:,}，K={p['K']:,}，训练来源分布 {p['eligible_visual_training']}。跨训练/开发重复组 {p['cross_split_components']}。")
    if picked:
        lines.append(f"- 已选 {picked['K']:,} 条，来源分布 {picked['sources']}，有序 ID 指纹 `{picked['ordered_raw_id_sha256']}`。")
    if steps:
        lines.append(f"- 最近已提交优化器更新 {steps['step']}/{steps['total']}，loss {steps['loss']:.6f}，梯度范数 {steps['grad_norm']:.6f}。")
    if trained:
        lines.append(f"- 已训练 {trained['unique_ids']:,} 个不同样本，优化器更新 {trained['optimizer_steps']:,} 次，adapter SHA-256 为 `{trained['sha256']}`。")
    if dev:
        for k,v in dev['dev'].items():
            lines.append(f"- {k} 独立开发集 {v['samples']} 条、{v['tokens']:,} 个监督 token。基础模型 NLL {base[k]['nll']:.6f}，重载后 NLL {v['nll']:.6f}。")
    else:
        lines.append("- 本运行最终 adapter、重载推理与开发集指标待验证。")
    lines.extend(["", "候选清单和分组统计见 `manifests/`，逐任务分数见 `scores/`，入选坐标和 ID 见 `selected_ids/`，训练与推理记录见 `logs/`。`source_lock.json` 与 `environment.lock` 记录实际版本。",
                  "", "运行 `bash reproduce.sh status` 更新报告，运行 `bash start_local.sh` 按本机空闲 GPU 恢复完整流程。"])
    write(root / "baseline_status.md", "\n".join(lines)+"\n")
    if PROD.name=="production":
        write("baseline_status.md","\n".join(lines)+"\n")
    print("\n".join(lines[:12]),flush=True)

if __name__ == "__main__":
    run()

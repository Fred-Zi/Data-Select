"""Audit the public selector's uncapped task floor and legacy undefined cases."""
import gzip
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
from full_io import PROD
from records import dumps, write

def audit(db, weights, capacities, fixed_k):
    raw_budget = 0.1 * sum(capacities.values())
    budget = {t: int(raw_budget * w / sum(weights.values())) for t,w in weights.items()}
    out = PROD / "selected_ids/original-floor-defined-tasks.jsonl.gz"
    missing = {}
    defined = 0
    with gzip.open(str(out)+".partial", "wt") as fh:
        for task, quota in sorted(budget.items()):
            with np.load(PROD/"scores"/(task+".npz")) as f:
                idx = np.argsort(f["gid"],kind="stable")
                gids, info, unique, rep, turns, groups, zero = (
                    f[k][idx] for k in ("gid","info","uni","rep","rounds","cluster","zero_distance")
                )
                if len(np.unique(groups)) <= 1:
                    missing[task] = "official representativeness divides by zero when no peer cluster exists"
                    continue
                if quota > len(idx):
                    missing[task] = "the unmodified quota exceeds task capacity"
                    continue
                # The published selector saves score components in float32, then uses NumPy's default argsort twice.
                def ranks(v):
                    return np.argsort(np.argsort(v.astype(np.float32))) / len(v)
                unique = unique.copy()
                unique[zero] = np.nan
                score = (ranks(info)*turns + ranks(unique) + ranks(rep))/(turns+2)
                rr = np.argsort(-score, kind="stable")[:quota]
                for rank,i in enumerate(rr,1):
                    g=int(gids[i])
                    key = db.execute("select record_key from records where gid=?",(g,)).fetchone()[0]
                    fh.write(dumps(dict(task=task,record_key=key.hex(),gid=g,score=float(score[i]),within_task_rank=rank))+"\n")
                defined += len(rr)
    os.replace(str(out)+".partial",out)
    write(PROD/"logs/original-floor-audit.json",json.dumps(dict(
        label="Original numerical and budget reconstruction on adapted Qwen features",
        global_target=fixed_k, native_ratio_times_N=raw_budget, floor_quotas=budget, total_requested_after_floor=sum(budget.values()),
        lost_to_floor=fixed_k-sum(budget.values()), capacities=capacities, defined_ids=defined,
        undefined_tasks=missing, official_full_selection_defined=not bool(missing),
        component_precision="reconstructed pair and Ward operations are FP64, public score arrays float32"
    ), indent=2))

if __name__=="__main__":
    s=json.loads((PROD/"manifests/selection-summary.json").read_text())
    db=sqlite3.connect(PROD/"state/corpus.sqlite")
    audit(db,s["task_weight"],s["task_capacity"],s["K"])

"""Validate the production Ward path above its SciPy cutoff and exercise crash recovery."""
import hashlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
import numpy as np
from features import SIG
from full_io import PROD
from full_ward import canonical, chain_ward, reference
from records import dumps,write

def run(mode):
    folder=PROD/"state/ward-real-validation"
    folder.mkdir(parents=True,exist_ok=True)
    fs=sorted(Path("artifacts/features",SIG,"janus").glob("*.npz"))[:3073]
    if len(fs)!=3073:raise ValueError("requires 3073 authentic image features from the Janus diagnostic pool")
    x=np.stack([np.load(p)["feature"] for p in fs]).astype(np.float64)
    if mode=="cpu-reference":
        l,h=reference(x)
        np.savez(folder/"scipy.npz",labels=canonical(l),heights=h)
        return
    import torch
    x=torch.from_numpy(x).to("cuda")
    primary=folder/"first"
    snapshot=folder/"intermediate.json"
    def observe():
        while not snapshot.exists():
            f=primary/"cursor.json"
            if f.exists():
                snapshot_data=f.read_text()
                obj=json.loads(snapshot_data)
                if 0<obj["k"]<len(fs)-1:
                    write(snapshot,snapshot_data)
                    return
                if obj["k"]==len(fs)-1:return
            time.sleep(.02)
    observer=threading.Thread(target=observe,daemon=True);observer.start()
    labels,h=chain_ward(x,primary)
    observer.join(timeout=5)
    if not snapshot.exists():raise RuntimeError("intermediate checkpoint missing")
    resumed=folder/"replayed";resumed.mkdir(exist_ok=True)
    for name in ("pairs.i32","heights.f64"):shutil.copyfile(primary/name,resumed/name)
    shutil.copyfile(snapshot,resumed/"cursor.json")
    l2,h2=chain_ward(x,resumed)
    with np.load(folder/"scipy.npz") as ref:
        error=float(np.max(np.abs(np.sort(h)-np.sort(ref["heights"]))))
        equal=bool(np.array_equal(canonical(labels),ref["labels"]))
    same=bool(np.array_equal(l2,labels) and np.array_equal(h,h2))
    if not equal or not same or error>1e-5:raise ValueError((equal,same,error))
    write(PROD/"logs/ward-large-resume.json",dumps(dict(rows=len(fs),source="Janus visual diagnostic features",checkpoint=json.loads(snapshot.read_text())["k"],identical_reference_partition=equal,identical_after_resume=same,max_ward_height_error=error,sorted_keys_sha256=hashlib.sha256("".join(p.stem for p in fs).encode()).hexdigest())))
if __name__=="__main__":
    run(sys.argv[1])

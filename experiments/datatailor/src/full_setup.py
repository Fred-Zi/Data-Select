"""Prepare immutable public inputs for the full visual-selection run."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import requests
from acquire import SETS, fetch
from full_io import PROD, catalog, profile
from records import write
from sources import lock_upstream

DEFAULTS = dict(
    visual_only=True, pools=["janus", "vinci"], seed=42, fraction=0.1, quota="by-source",
    epochs=1, context=32768, min_pixels=65536, max_pixels=1048576, bf16=True, rank=16,
    alpha=32, dropout=0.05, lr=1e-4, weight_decay=0, warmup_ratio=0.03,
    grad_accum=16, microbatch=1, ward="exact-nearest-neighbor-chain", disk_reserve_gib=0,
    feature_overlap_max_tokens=6400,
)

def setup():
    for name in ("state", "configs", "logs", "manifests", "scores", "adapters", "selected_ids", "training"):
        (PROD / name).mkdir(parents=True, exist_ok=True)
    for path in ("artifacts","configs","logs","downloads"):
        Path(path).mkdir(exist_ok=True)
    cfg = PROD / "configs/run.json"
    if not cfg.exists():
        write(cfg, json.dumps(DEFAULTS, indent=2))
    run_config=json.loads(cfg.read_text())
    for key in ("visual_only","pools","seed","fraction","context","min_pixels","max_pixels","bf16","microbatch","ward"):
        if run_config.get(key)!=DEFAULTS[key]:
            raise ValueError(f"unsupported setting for the locked data and model contract: {key}")
    if run_config["quota"] not in ("by-source","pooled") or run_config["epochs"]<1:
        raise ValueError("invalid source quota or epoch count")
    if not Path("logs/datatailor-commit.json").exists() or not Path("logs/VinciCoder-git.json").exists():
        lock_upstream()
    for pool in ("janus", "vinci"):
        repo, rev, typ, folder = SETS[pool]
        tree = Path("configs", repo.split("/")[1]+".tree.json")
        if not tree.exists():
            url = f"https://hf-mirror.com/api/{typ}/{repo}/tree/{rev}{folder}"
            r = requests.get(url, timeout=(12, 80))
            r.raise_for_status()
            entries = r.json()
            if not any(e["path"].endswith(".parquet") for e in entries):
                raise ValueError(("empty source tree", repo))
            write(tree, json.dumps(entries))
    fetch("model")
    entries = catalog()
    footer = PROD / "manifests/footer-summary.json"
    if not footer.exists():
        profile()
    else:
        assert {e["path"] for e in entries} == {e["path"] for e in json.loads(footer.read_text())}
    files = [json.loads(path.read_text()) for path in sorted(Path("downloads/model").rglob("*.lock.json"))]
    lock = dict(
        datatailor=json.loads(Path("logs/datatailor-commit.json").read_text()),
        vincicoder_readme=json.loads(Path("logs/VinciCoder-git.json").read_text()),
        inputs={k:dict(repo=v[0], revision=v[1]) for k,v in SETS.items()},
        model_files=files, public_shards=entries,
    )
    write(PROD / "source_lock.json", json.dumps(lock, indent=2))
    if PROD==Path("production"):
        write("source_lock.json",json.dumps(lock,indent=2))
    subprocess.run([".venv/bin/python", "src/envlock.py"], check=True)
    write(PROD / "environment.lock", Path("environment.lock").read_text())
    tracked = sorted(Path("src").glob("*.py")) + sorted(Path("src").glob("*.sh")) + [Path("reproduce.sh"),Path("start_local.sh")]
    write(PROD / "configs/implementation-sha256.json",
          json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}, indent=2))
    print(f"Ready: {len(entries)} pinned public shards, {len(files)} verified local model files", flush=True)

if __name__ == "__main__":
    setup()

import concurrent.futures as futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

import requests

BASE = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
MODELS = {"Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
          "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41"}


def fetch(job):
    repo, rev, entry = job
    name = entry["path"]
    dest = Path("models") / repo.split("/")[1] / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists():
        subprocess.run(["curl", "-fLsS", "-C", "-", "--retry", "5", "--retry-all-errors",
                        "--connect-timeout", "10", "--speed-time", "45", "--speed-limit", "1024",
                        "-o", str(part), f"{BASE}/{repo}/resolve/{rev}/{name}?download=true"], check=True)
        if part.stat().st_size != entry["size"]:
            raise ValueError((name, part.stat().st_size, entry["size"]))
    p = dest if dest.exists() else part
    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if "lfs" in entry and entry["lfs"]["oid"] != sha:
        raise ValueError((name, sha, entry["lfs"]["oid"]))
    if p == part:
        part.replace(dest)
    print(repo, name, dest.stat().st_size, sha, flush=True)
    return {"repo": repo, "rev": rev, "path": name, "sha256": sha, "bytes": entry["size"]}


if __name__ == "__main__":
    jobs = []
    for repo, rev in MODELS.items():
        r = requests.get(f"{BASE}/api/models/{repo}/tree/{rev}", timeout=20)
        r.raise_for_status()
        for e in r.json():
            if e["path"].endswith((".json", ".safetensors", ".txt")):
                jobs.append((repo, rev, e))
    with futures.ThreadPoolExecutor(max_workers=8) as worker:
        lock = list(worker.map(fetch, jobs))
    Path("public/models.lock.json").write_text(json.dumps(lock, indent=2))

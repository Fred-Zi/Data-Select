"""Summarize reproducibility evidence produced on this host."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from public_data import POOLS,atomic,jbytes,sha

def run(*cmd):
    return subprocess.check_output(cmd,text=True).strip()

out={"protocol":"public-qwen3vl-v1-independent-autodl-self-filter","models":json.loads(Path("public/models.lock.json").read_bytes()),
     "sources":{},"method":{"github":"https://github.com/RayRuiboChen/Self-Filter","commit":"02638fc695d011dd9defe52736c45aa606fecb60"}}
commit=json.loads(Path("public/sf_git_commit.json").read_bytes())
tree=run("git","-C","public/sf-commit","write-tree")
assert commit["tree"]["sha"]==tree and commit["sha"]==out["method"]["commit"]
out["method"].update(verified_git_tree=tree,tar_sha256=sha(Path("public/sf.tar.gz").read_bytes()))
out["vinci_readme_commit"]=json.loads(Path("public/vinci_github.json").read_bytes())["sha"]
assert "DocTron-Hub/VinciCoder-1.6M-SFT" in Path("public/VinciCoder.README.md").read_text()
for pool,(repo,rev) in POOLS.items():
    tree_entries=json.loads(Path(f"public/{pool}.tree.json").read_bytes())
    out["sources"][pool]={"repo":repo,"revision":rev,"parquet_lfs_sha256":{x["path"]:x["lfs"]["oid"] for x in tree_entries if "lfs" in x}}
out["public_files"]={p.name:sha(p.read_bytes()) for p in Path("public").iterdir() if p.is_file()}
out["code"]={str(p):sha(p.read_bytes()) for p in [*Path("src").glob("*.py"),*Path("configs").glob("*.json"),Path("reproduce.sh")] if p.exists()}
out["range_hashes_file"]="logs/range_sha256.jsonl"
log=Path(out["range_hashes_file"])
with log.open("w") as f:
    for p in sorted(Path("data/ranges").glob("*/*")):
        with p.open("rb") as fd:h=hashlib.file_digest(fd,"sha256").hexdigest()
        f.write(json.dumps({"lfs":p.parent.name,"byte_range":p.name,"sha256":h})+"\n")
atomic("source_lock.json",json.dumps(out,ensure_ascii=False,indent=2).encode())
pip=run(".venv/bin/python","-m","pip","freeze","--all")
atomic("environment.lock",(platform.platform()+"\n"+platform.python_version()+"\n"+run("nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv")+"\n"+pip+"\n").encode())

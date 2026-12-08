"""Fetch the public artifacts with pinned revisions; uses the machine's HTTPS route."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import requests
from public_data import BASE,POOLS,atomic

def http(url):
    r=requests.get(url,timeout=(12,60))
    r.raise_for_status()
    return r

def remember(path,url):
    if not path.is_file():atomic(path,http(url).content)
    return path

if __name__=="__main__":
    pub=Path("public")
    for pool,(repo,rev) in POOLS.items():
        name=repo.split("/")[-1]
        remember(pub/(name+".json"),f"{BASE}/api/datasets/{repo}/revision/{rev}")
        remember(pub/(name+".README.md"),f"{BASE}/datasets/{repo}/resolve/{rev}/README.md")
    rev="02638fc695d011dd9defe52736c45aa606fecb60"
    remember(pub/"sf_git_commit.json",f"https://api.github.com/repos/RayRuiboChen/Self-Filter/git/commits/{rev}")
    archive=remember(pub/"sf.tar.gz",f"https://codeload.github.com/RayRuiboChen/Self-Filter/tar.gz/{rev}")
    work=pub/"sf-commit"
    if not (work/"scripts").exists():
        work.mkdir(parents=True,exist_ok=True)
        subprocess.run(["tar","-xf",str(archive),"--strip-components=1","-C",str(work)],check=True)
    for cmd in (["init","-q"],["add","-f","."]):
        subprocess.run(["git","-C",str(work),*cmd],check=True)
    doc=json.loads(remember(pub/"vinci_github.json","https://api.github.com/repos/DocTron-hub/VinciCoder/commits/6367f85fa9267fc59ce880beaac0cf4fa5a58553").read_bytes())
    rd=pub/"VinciCoder.README.md"
    if not rd.is_file():
        reply=http("https://api.github.com/repos/DocTron-hub/VinciCoder/contents/README.md?ref="+doc["sha"]).json()
        atomic(rd,base64.b64decode(reply["content"]))

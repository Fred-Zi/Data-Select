"""Fetch immutable Hub artifacts. Verify git-blob or LFS digest before publishing."""
import argparse, concurrent.futures, hashlib, json, os, threading, time
from pathlib import Path
import requests

ROOT = Path.cwd()
SETS = {
    "model": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "models", ""),
    "janus": ("QiushiSun/JanusCode-800K", "85d0a762853d98ddeca92e2de64189063809c010", "datasets", "/data"),
    "vinci": ("DocTron-Hub/VinciCoder-1.6M-SFT", "974a038fb6f695e7a935112d4df430926fc468b3", "datasets", ""),
}
VINCI = ["plot2code_graphic", "plot2code_circuit", "plot2code_mmd", "plot2code_molecule", "img2latex_1", "img2svg_refine", "web2html_refine"]
CHUNK = 32 * 1024**2
def fetch(kind):
    repo, rev, typ, folder = SETS[kind]
    target = Path("downloads",kind)
    target.mkdir(parents=True,exist_ok=True)
    tree = Path("configs",repo.split("/")[1]+".tree.json")
    if not tree.exists():
        r=requests.get(f"https://hf-mirror.com/api/{typ}/{repo}/tree/{rev}{folder}", timeout=45)
        r.raise_for_status()
        tree.write_bytes(r.content)
    entries=json.loads(tree.read_text())
    if kind=="janus":
        entries=[x for x in entries if "-00000-of" in x["path"]]
    if kind=="vinci":
        entries=[x for x in entries if Path(x["path"]).stem in VINCI]
    entries.sort(key=lambda x:x["size"])
    for e in entries:
        if e["path"].startswith("."): continue
        path=target/e["path"]
        path.parent.mkdir(parents=True,exist_ok=True)
        state=Path(str(path)+".ranges")
        temp=Path(str(path)+".part")
        lock=Path(str(path)+".lock.json")
        if path.is_file() and lock.is_file() and path.stat().st_size==e["size"]: continue
        size=e["size"]
        with temp.open("ab") as fp: fp.truncate(size)
        done=set(map(int,state.read_text().split())) if state.exists() else set()
        mutex=threading.Lock()
        urls=[f"https://hf-mirror.com/{'datasets/' if typ=='datasets' else ''}{repo}/resolve/{rev}/{e['path']}"]
        if kind=="model": urls.insert(0,f"https://modelscope.cn/models/{repo}/resolve/master/{e['path']}")
        print("fetch",path,size,"chunks already verified-length",len(done),flush=True)
        def part(i):
            if i in done: return
            a=i*CHUNK; b=min(size,a+CHUNK)-1
            for attempt in range(8):
                try:
                    url=urls[attempt%len(urls)]+f"?dtpart={i}"
                    with requests.get(url,headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},stream=True,timeout=(10,75)) as r:
                        r.raise_for_status()
                        if r.status_code==206: assert r.headers["Content-Range"]==f"bytes {a}-{b}/{size}",r.headers.get("Content-Range")
                        elif a!=0 or b+1!=size: raise ValueError("range ignored")
                        length=0
                        with temp.open("r+b") as out:
                            out.seek(a)
                            for buf in r.iter_content(1024**2):
                                if length+len(buf)>b-a+1: raise ValueError("oversize response")
                                out.write(buf);length+=len(buf)
                        assert length==b-a+1,(length,b-a+1)
                    with mutex,state.open("a") as f: f.write(str(i)+"\n")
                    return
                except Exception as ex:
                    print("retry",kind,path.name,i,attempt,type(ex).__name__,flush=True)
                    if attempt==7: raise RuntimeError(f"failed {path}:{i}") from None
                    time.sleep(min(1+attempt,5))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(part,range((size+CHUNK-1)//CHUNK)))
        h=hashlib.sha256()
        git=hashlib.sha1(f"blob {size}\0".encode())
        with temp.open("rb") as fp:
            for buf in iter(lambda:fp.read(8*1024**2),b""): h.update(buf);git.update(buf)
        actual=h.hexdigest()
        if (actual!=e["lfs"]["oid"] if "lfs" in e else git.hexdigest()!=e["oid"]):
            state.unlink(missing_ok=True)
            raise ValueError(f"digest mismatch: {path}")
        os.replace(temp,path)
        lock.write_text(json.dumps(dict(repo=repo,revision=rev,path=e["path"],sha256=actual,size=size,git_blob=e["oid"]),indent=2))
        print("verified",path,actual,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=SETS);fetch(p.parse_args().kind)


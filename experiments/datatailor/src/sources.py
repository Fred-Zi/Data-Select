import base64,hashlib,json, os, subprocess, tarfile
from pathlib import Path
import requests
from acquire import SETS
from records import write,digest,dumps
DT="d6fa5eb6bc2920a561c614abb6b841a128affb92"
VC="6367f85fa9267fc59ce880beaac0cf4fa5a58553"
def get(url):
    r=requests.get(url,timeout=(12,180));r.raise_for_status();return r.content
def lock_upstream():
    for s in ["upstream","configs","logs"]:Path(s).mkdir(exist_ok=True)
    api="https://api.github.com/repos/Yuqifan1117/DataTailor"
    c=json.loads(get(api+"/git/commits/"+DT));assert c["sha"]==DT
    f=Path("logs/dt-tree.json")
    tree=json.loads(get(api+"/git/trees/"+c["tree"]["sha"]+"?recursive=1"))
    assert tree["sha"]==c["tree"]["sha"] and not tree["truncated"]
    write(f,dumps(tree))
    archive=Path("upstream/DataTailor.tar.gz")
    if not archive.exists():archive.write_bytes(get("https://codeload.github.com/Yuqifan1117/DataTailor/tar.gz/"+DT))
    out=Path("upstream/verified-tree")
    if not (out/"datatailor_selector.py").exists():
        out.mkdir(exist_ok=True)
        subprocess.run(["tar","-xzf",str(archive),"--strip-components=1","-C",str(out)],check=True)
    for e in tree["tree"]:
        if e["type"]=="blob":
            got=subprocess.check_output(["git","hash-object",str(out/e["path"])],text=True).strip()
            assert got==e["sha"],e["path"]
    u=f"https://api.github.com/repos/DocTron-hub/VinciCoder/contents/README.md?ref={VC}"
    v=json.loads(get(u));d=base64.b64decode(v["content"])
    assert b"doctron-hub/vincicoder-1.6m-sft" in d.lower()
    assert hashlib.sha1(f"blob {len(d)}\0".encode()+d).hexdigest()==v["sha"]
    Path("logs/VinciCoder-readme.md").write_bytes(d)
    write("logs/VinciCoder-git.json",dumps(dict(commit=VC,blob=v["sha"])))
    write("logs/datatailor-commit.json",dumps(dict(commit=DT,git_tree=c["tree"]["sha"],archive_sha256=digest(archive.read_bytes()),blobs_checked=sum(e["type"]=="blob" for e in tree["tree"]))))
def lock_all():
    out=dict(datatailor=json.load(open("logs/datatailor-commit.json")),vincicoder_readme=json.load(open("logs/VinciCoder-git.json")),inputs={k:dict(repo=v[0],revision=v[1]) for k,v in SETS.items()},files=[])
    for f in sorted(Path("downloads").rglob("*.lock.json")):out["files"].append(json.loads(f.read_text()))
    write("source_lock.json",json.dumps(out,indent=2))
if __name__=="__main__":
    import sys
    if sys.argv[1]=="upstream":lock_upstream()
    else:lock_all()


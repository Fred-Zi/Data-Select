import concurrent.futures as futures
import hashlib,json,os
from pathlib import Path
from full_io import catalog,local_path,fetch_shard
from records import write

def h(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def bind(src,dst,spec):
    if h(src)!=spec["sha256"]: return False
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():dst.symlink_to(src.resolve())
    write(str(dst)+".lock.json",json.dumps(spec));return True

def models():
    lock=json.load(open("production/source_lock.json"))
    for m in lock['model_files']:
        dest=Path("downloads/model",m["path"])
        if not any((p/m["path"]).is_file() and bind(p/m["path"],dest,m) for p in
          (Path("/storage/zjs/modelhub/Qwen3-VL-8B-Instruct"),Path("/storage/zjs/prism_transfer_20261128/base"))):
            print("fetch model file",m["path"],flush=True)
    from acquire import fetch
    fetch("model")
    write("hostlogs/model.ready","verified")
def get(e):
    dest=local_path(e);lock=Path(str(dest)+".lock.json")
    if dest.is_file() and lock.is_file():return
    spec=dict(sha256=e["sha256"],repo=e["repo"],revision=e["rev"],path=e["path"],size=e["size"])
    if e["pool"]=="janus":
        local=Path("/storage/zjs/data/JanusCode-800K",e["path"])
        if local.is_file() and bind(local,dest,spec):return
    dest.parent.mkdir(parents=True,exist_ok=True)
    p=fetch_shard(e)
    if p!=dest:os.replace(p,dest)
    write(lock,json.dumps(spec))
    print("ready",e["id"],flush=True)
if __name__=="__main__":
    import sys
    if sys.argv[1]=="model":models()
    else:
        es=catalog()
        priorities=[26,29,33,34,35]
        todo=[es[i] for i in priorities] if sys.argv[1]=="remaining" else [e for e in es if e['id'] not in priorities]
        with futures.ThreadPoolExecutor(3) as ex:list(ex.map(get,todo))

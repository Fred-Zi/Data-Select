import hashlib,json,os,shutil
from pathlib import Path
from full_io import PROD
from records import dumps,write

def reclaim_vectors(roots,required):
    if not (PROD/"state/selection.done").is_file():
        return
    # Only regenerateable feature buffers from this exact completed selection may be released.
    # Per-record scores, ranks, labels, IDs and raw immutable source coordinates remain durable.
    candidates=[]
    for key,directory in roots.items():
        for path in directory.glob("features-shard-*.bf16"):
            location=PROD/"state"/(path.name+".location.json")
            if location.exists() and json.loads(location.read_text())["mount"]==key:
                candidates.append((path.stat().st_size,path))
    for size,path in sorted(candidates,reverse=True):
        if max(shutil.disk_usage(p).free for p in roots.values())>=required:break
        with path.open("rb") as f:
            h=hashlib.file_digest(f,"sha256").hexdigest()
        write(PROD/"logs/vector-cache"/(path.name+".json"),
              dumps(dict(filename=path.name,size=size,sha256=h,reason="space needed after final scores and IDs committed")))
        path.unlink()

def allocation(label,nbytes):
    f=PROD/"state"/(label+".location.json")
    roots={"data":PROD/"objects","system":Path(os.environ.get("DT_OVERFLOW",str(Path.home()/("datatailor-visual-overflow-"+PROD.name))))}
    if f.exists():
        spec=json.loads(f.read_text());return roots[spec["mount"]]/label
    for p in roots.values():p.mkdir(exist_ok=True,parents=True)
    if max(shutil.disk_usage(r).free for r in roots.values())<nbytes and (
        label.startswith("pack-") or label=="mixed-train-state.pt"
    ):
        reclaim_vectors(roots,nbytes)
    available=sorted(((shutil.disk_usage(p).free,k,p) for k,p in roots.items()),reverse=True)
    free,k,p=available[0]
    if free<nbytes:raise OSError(f"insufficient space for {label}: {nbytes}, largest {free}")
    write(f,dumps(dict(mount=k,bytes_requested=nbytes)))
    return p/label


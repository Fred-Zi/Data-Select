"""Public-snapshot I/O for full visual-only DataTailor. Run from the project root."""
import concurrent.futures, contextlib, hashlib, json, os, shutil, struct, threading, time
from pathlib import Path
import requests,pyarrow.parquet as pq
from records import write,dumps,digest
from acquire import SETS

PROD=Path(os.environ.get("DT_OUTPUT","production"))
STAGING=Path(os.environ.get("DT_SHARD_STAGE","/dev/shm/datatailor-visual-645911b4"))
NDATA=4096
def catalog():
    items=[]
    for pool in ("janus","vinci"):
        repo,rev,typ,_=SETS[pool]
        tree=json.load(open(Path("configs",repo.split("/")[1]+".tree.json")))
        for ent in sorted(tree,key=lambda e:e["path"]):
            if not ent["path"].endswith(".parquet"):continue
            shard=ent["path"]
            items.append(dict(id=len(items),pool=pool,repo=repo,rev=rev,path=shard,size=ent["size"],sha256=ent["lfs"]["oid"],task=Path(shard).stem.split("-000")[0],url=f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{shard}"))
    return items
def local_path(e):return Path("downloads",e["pool"],e["path"])
def span(e,a,b,stream=False,attempt=0):
    base=e["url"]
    if attempt in (3,7):
        base=base.replace("https://hf-mirror.com/","https://huggingface.co/",1)
    url=base+f"?dtfullrange={a}_{b}"
    if attempt:url+=f"&renew={int(time.time())}"
    r=requests.get(url,headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},stream=stream,timeout=(12,100))
    r.raise_for_status()
    if r.status_code!=206 or r.headers.get("content-range")!=f"bytes {a}-{b}/{e['size']}":
        r.close();raise RuntimeError("unexpected Content-Range")
    return r
def footer(e):
    import io
    n=e["size"];start=max(0,n-65536)
    with span(e,start,n-1) as r:last=r.content
    length=struct.unpack("<I",last[-8:-4])[0];assert last[-4:]==b"PAR1"
    if length+8<=len(last):tail=last[-length-8:]
    else:
        with span(e,n-8-length,n-1) as r:tail=r.content
    md=pq.read_metadata(io.BytesIO(b"PAR1"+tail))
    sums={};imgstats=[]
    for g in range(md.num_row_groups):
        rg=md.row_group(g)
        for c in range(rg.num_columns):
            x=rg.column(c);name=x.path_in_schema
            if name in ("image","images.list.element.bytes"):
                s=x.statistics
                imgstats.append((rg.num_rows,x.num_values,s.null_count if s is not None and s.has_null_count else None))
    return dict(shard_id=e["id"],source=e["pool"],path=e["path"],rows=md.num_rows,groups=md.num_row_groups,columns=md.schema.names,image_statistics=imgstats)
def profile():
    es=catalog();write(PROD/"configs/catalog.json",json.dumps(es,indent=2))
    def one(e):
        for i in range(5):
            try:return footer(e)
            except Exception:
                if i==4:raise
                time.sleep(i+1)
    with concurrent.futures.ThreadPoolExecutor(5) as ex:out=list(ex.map(one,es))
    write(PROD/"manifests/footer-summary.json",json.dumps(out,indent=2))
    print([(p,sum(x["rows"] for x in out if x["source"]==p)) for p in ("janus","vinci")],flush=True)

def fetch_shard(e):
    local=local_path(e);lock=Path(str(local)+".lock.json")
    if local.exists() and lock.exists() and local.stat().st_size==e["size"] and json.load(lock.open())["sha256"]==e["sha256"]:return local
    STAGING.mkdir(exist_ok=True,parents=True)
    path=STAGING/f"{e['id']:02d}-{e['sha256'][:12]}.parquet"
    if path.exists() and path.stat().st_size==e["size"]:return path
    size=e["size"];seg=32*1024**2
    part=path.with_suffix(".partial");state=path.with_suffix(".ranges")
    if not part.exists():state.unlink(missing_ok=True)
    with part.open("ab") as f:f.truncate(size)
    done=set(map(int,state.read_text().split())) if state.exists() else set()
    lk=threading.Lock()
    def load(i):
        if i in done:return
        a=i*seg;b=min(a+seg,size)-1
        for attempt in range(9):
            try:
                with span(e,a,b,True,attempt) as r,part.open("r+b") as fh:
                    fh.seek(a);n=0
                    for data in r.iter_content(1<<20):
                        if n+len(data)>b-a+1:raise ValueError("oversized range")
                        fh.write(data);n+=len(data)
                    if n!=b-a+1:raise IOError("short range")
                with lk,state.open("a") as f:f.write(str(i)+"\n")
                return
            except Exception as ex:
                print("range retry",e["id"],i,attempt,type(ex).__name__,flush=True)
                if attempt==8:raise RuntimeError(f"shard {e['id']} range {i} failed") from None
                time.sleep(min(2+attempt,20))
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("DT_FETCH_WORKERS","8"))) as ex:list(ex.map(load,range((size+seg-1)//seg)))
    with part.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
    if h!=e["sha256"]:
        state.unlink(missing_ok=True);raise ValueError("shard digest mismatch")
    os.replace(part,path);state.unlink(missing_ok=True)
    print("verified public shard",e["id"],size,h,flush=True)
    return path
def release_temp(path):
    if path.parent==STAGING:path.unlink(missing_ok=True)
if __name__=="__main__":profile()


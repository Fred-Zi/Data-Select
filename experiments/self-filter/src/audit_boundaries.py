from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from public_data import Source,atomic,entries,jbytes,pq

def audit(e):
    stem=Path(e["path"]).stem
    out=Path("logs/boundaries",stem+".json")
    if out.exists():return
    pf=pq.ParquetFile(Source("janus",e))
    offset=0; counts=Counter();examples=[]
    for g in range(pf.num_row_groups):
        t=pf.read_row_group(g,columns=["messages.list.element.role","images.list.element.path"],use_threads=False)
        for i,r in enumerate(t.to_pylist()):
            roles=[m["role"] for m in r["messages"]]
            k=(len(r["images"] or []),roles.count("assistant"))
            counts[k]+=1
            if (k[0]>1 or k[1]>1) and len(examples)<12:examples.append({"row":offset+i,"group":g,"shape":k})
        offset+=t.num_rows
    atomic(out,jbytes({"shard":e["path"],"total":offset,"image_count_assistant_turns":{str(k):v for k,v in counts.items()},"examples":examples}))
    print(stem,counts,flush=True)
with ThreadPoolExecutor(max_workers=6) as t:list(t.map(audit,entries("janus")))

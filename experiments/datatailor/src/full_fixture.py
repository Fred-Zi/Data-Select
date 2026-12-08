"""Bounded real-data integration fixture for the new full-pool path, isolated from production."""
import json,os
from pathlib import Path
from full_census import connect,schema
from full_io import PROD,catalog
from records import write,lines,digest,dumps
def run():
    if PROD==Path("production"):raise ValueError("test output must be separate")
    for d in ["configs","logs","state","scores","manifests","training","selected_ids","adapters"]:(PROD/d).mkdir(parents=True,exist_ok=True)
    cfg=json.load(open("production/configs/run.json"));cfg["epochs"]=1;cfg.pop("short_updates",None)
    write(PROD/"configs/run.json",json.dumps(cfg,indent=2))
    db=connect();schema(db);shards={(e["pool"],e["path"]):e["id"] for e in catalog()};g=0
    for pool in ("janus","vinci"):
        rows=[r for r in lines(f"manifests/{pool}/1000.jsonl") if r["image_count"]]
        rows.sort(key=lambda r:digest("42|production-route-test|"+r["record_key"]))
        for r in rows[:256]:
            sid=shards[(pool,r["shard_path"])]
            db.execute("insert or replace into records(gid,sid,source_row,record_key,status,nimg,roles,turns,length,supervised,family,code,answer,normcode,imgs,image_order) values("+','.join(['?']*16)+")",(g,sid,r["row_index"],bytes.fromhex(r["record_key"]),"eligible",r["image_count"],",".join(r["roles"]),r["rounds"],r["audit"]["length"],r["audit"]["supervised"],bytes.fromhex(r["template_family"]),bytes.fromhex(r["code_sha256"]),bytes.fromhex(r["answer_sha256"]),bytes.fromhex(r["normalized_code"]),b"".join(bytes.fromhex(h) for h in r["image_sha256"]),r["stratum"][-1]));g+=1
    db.commit();write(PROD/"state/census.done",dumps(dict(rows=g,scope="real-image joint route integration only")))
if __name__=="__main__":run()


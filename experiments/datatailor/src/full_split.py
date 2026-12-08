"""Group visual records across both public sources before independent dev or scoring."""
from collections import Counter,defaultdict
import gzip,hashlib,json,os,sqlite3,time
from pathlib import Path
import numpy as np
from full_census import connect
from full_io import PROD,catalog
from records import dumps,write,digest

def run():
    if not (PROD/"state/census.done").exists():raise RuntimeError("census incomplete")
    db=connect();es=catalog();total=db.execute("select count(*) from records").fetchone()[0]
    parent=np.arange(total,dtype=np.int32);sz=np.ones(total,dtype=np.int32)
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=int(parent[a])
        return int(a)
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:
            if sz[a]<sz[b] or sz[a]==sz[b] and a>b:a,b=b,a
            parent[b]=a;sz[a]+=sz[b]
    seen={}
    q="select gid,family,normcode,imgs from records where status='eligible' order by gid"
    for gid,f,nd,imgs in db.execute(q):
        for word in [b't'+f,b'c'+nd]+[b'i'+imgs[j:j+32] for j in range(0,len(imgs),32)]:
            owner=seen.setdefault(word,gid)
            if owner!=gid:union(gid,owner)
    del seen
    # group sizes by task/modality stratum. Task domains represented by a single component remain in training.
    gids_by_stratum=defaultdict(Counter);tot=Counter();component=Counter()
    q="select gid,sid,nimg,turns,image_order from records where status='eligible' order by gid"
    for gid,sid,ni,nr,order in db.execute(q):
        g=find(gid);s=(es[sid]["pool"],es[sid]["task"],min(ni,2),min(nr,2),order)
        gids_by_stratum[s][g]+=1;tot[s]+=1;component[g]+=1
    hold=set();remaining=tot.copy()
    for pool in ("janus","vinci"):
        strata=sorted(s for s in tot if s[0]==pool);want=max(2,(48+len(strata)-1)//len(strata))
        for s in strata:
            m=gids_by_stratum[s];n=sum(m.get(g,0) for g in hold)
            if n>=want:continue
            choices=sorted(m,key=lambda g:(0 if m[g]>=want else 1,abs(component[g]-want),digest("42|dev-group|"+str(g))))
            for g in choices:
                if g in hold:continue
                impact={j:t[g] for j,t in gids_by_stratum.items() if g in t}
                if any(remaining[j]<=v for j,v in impact.items()):continue
                hold.add(g);remaining.subtract(impact);n+=m[g]
                if n>=want:break
        have=sum(sum(gids_by_stratum[s].get(g,0) for g in hold) for s in strata)
        if have<32:
            combined=Counter()
            for s in strata:combined.update(gids_by_stratum[s])
            for g in sorted(combined,key=lambda g:(abs(component[g]-(40-have)),digest("42|dev-fill|"+str(g)))):
                if g in hold:continue
                impact={j:t[g] for j,t in gids_by_stratum.items() if g in t}
                if any(remaining[j]<=v for j,v in impact.items()):continue
                hold.add(g);remaining.subtract(impact);have+=combined[g]
                if have>=40:break
    # Maintain at most 32 seeded dev candidates per stratum; never return residual rows of held groups to train.
    import heapq
    dev_cands=defaultdict(list)
    changes=[]
    q="select gid,sid,record_key,nimg,turns,image_order from records where status='eligible' order by gid"
    for gid,sid,key,ni,nr,order in db.execute(q):
        g=find(gid);split="held-family" if g in hold else "train"
        if g in hold:
            s=(es[sid]["pool"],es[sid]["task"],min(ni,2),min(nr,2),order)
            h=int(digest("42|dev-row|"+key.hex()),16);hp=dev_cands[s];heapq.heappush(hp,(-h,gid))
            if len(hp)>32:heapq.heappop(hp)
        changes.append((g,split,gid))
        if len(changes)>=10000: db.executemany("update records set group_id=?,split=? where gid=?",changes);db.commit();changes=[]
    if changes:db.executemany("update records set group_id=?,split=? where gid=?",changes);db.commit()
    for pool in ("janus","vinci"):
        lists={s:sorted([(-h,gid) for h,gid in v],reverse=True) for s,v in dev_cands.items() if s[0]==pool}
        ids=[]
        while len(ids)<32 and any(lists.values()):
            for s in sorted(lists):
                if lists[s]:ids.append(lists[s].pop()[1])
                if len(ids)==32:break
        if len(ids)!=32:raise ValueError(("insufficient group-isolated dev",pool,len(ids)))
        db.executemany("update records set split='dev' where gid=?",[(i,) for i in ids]);db.commit()
    mixed=db.execute("select count(*) from (select group_id from records where status='eligible' group by group_id having min(split)='dev' and max(split)='train' or min(split)='held-family' and max(split)='train')").fetchone()[0]
    if mixed:raise RuntimeError("dev/train overlap")
    db.execute("create index if not exists ix_split_sid on records(split,sid,source_row)");db.commit()
    totals=Counter();statuses=Counter()
    for sid,status,part,n in db.execute("select sid,status,split,count(*) from records group by sid,status,split"):
        statuses[(es[sid]["pool"],status,part)]+=n
        if part=="train":totals[es[sid]["pool"]]+=n
    n=sum(totals.values());k=(n+5)//10
    summary=dict(seed=42,eligible_visual_training=dict(totals),N=n,K=k,groups=len(component),held_groups=len(hold),cross_split_components=mixed,
      status=[dict(source=p,status=s,split=pt,count=c) for (p,s,pt),c in statuses.items()])
    write(PROD/"manifests/population.json",json.dumps(summary,ensure_ascii=False,indent=2));print(summary,flush=True)
    for split in ("train","dev"):
        p=PROD/"manifests"/(split+"-visual.jsonl.gz")
        with gzip.open(str(p)+".tmp","wt",compresslevel=2) as f:
            for gid,sid,idx,key,ni,roles,nr,ln,ns,fam,code,ans,imgs,order,g in db.execute("select gid,sid,source_row,record_key,nimg,roles,turns,length,supervised,family,code,answer,imgs,image_order,group_id from records where split=? order by gid",(split,)):
                e=es[sid];f.write(dumps(dict(gid=gid,record_key=key.hex(),source=e['pool'],task=e['task'],shard=e['path'],row=idx,images=[imgs[j:j+32].hex() for j in range(0,len(imgs),32)],roles=roles,turns=nr,tokens=ln,supervised=ns,template=fam.hex(),code=code.hex(),answer=ans.hex(),order=order,group=g))+"\n")
        os.replace(str(p)+".tmp",p)
    p=PROD/"manifests/eligibility-excluded.jsonl.gz"
    with gzip.open(str(p)+".tmp","wt",compresslevel=2) as f:
        q="select gid,sid,source_row,record_key,status,nimg,length,group_id,split from records where status!='eligible' or split='held-family' order by gid"
        for gid,sid,idx,key,status,ni,ln,group,split in db.execute(q):
            e=es[sid]
            f.write(dumps(dict(gid=gid,record_key=key.hex(),source=e["pool"],shard=e["path"],row=idx,
                reason=split if split=="held-family" else status,group=group,length=ln,
                image_count=ni if ni or status=="no-image" else None))+"\n")
    os.replace(str(p)+".tmp",p)
    db.execute("pragma wal_checkpoint(truncate)")
    write(PROD/"state/split.done",dumps(summary))
if __name__=="__main__":run()


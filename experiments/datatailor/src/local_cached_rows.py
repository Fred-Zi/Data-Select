"""Use local pinned Arrow data after validating its native fields against public and frozen inputs."""
import bisect,collections,concurrent.futures,hashlib,io,itertools,json,os,struct
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from full_io import PROD,catalog,span
from records import write,dumps
root=Path(os.environ.get("DT_VINCI_ARROW","/storage/zjs/data/VinciCoder-1.6M-SFT/train"))
folder=Path("scratch/native-input")
def marker(e):return folder/f"{e['id']}.json"
def build():
    es=[e for e in catalog() if e["pool"]=="vinci"];folder.mkdir(parents=True,exist_ok=True)
    sizes={x["shard_id"]:x["rows"] for x in json.loads((PROD/"manifests/footer-summary.json").read_text())}
    info=json.loads((root/"dataset_info.json").read_text())
    expected=[f"hf://datasets/{e['repo']}@{e['rev']}/{e['path']}" for e in es]
    assert list(info["download_checksums"])==expected
    assert [info["download_checksums"][url]["num_bytes"] for url in expected]==[e["size"] for e in es]
    files=[];offset=0
    parts=json.loads((root/"state.json").read_text())["_data_files"]
    n_total=info["splits"]["train"]["num_examples"]
    needed=[];pos=0
    for e in es:
        if e["id"] in (26,29,33,34,35):needed.append((pos,pos+sizes[e["id"]]))
        pos+=sizes[e["id"]]
    for i,entry in enumerate(parts):
        expected_rows=n_total//len(parts)+int(i<n_total%len(parts))
        path=root/entry["filename"]
        with pa.memory_map(str(path),"r") as f:
            tab=pa.ipc.open_stream(f).read_all()
            assert tab.column_names==["user_content","assistant_content","image"]
            if any(offset<b and offset+expected_rows>a for a,b in needed):
                assert len(tab)==expected_rows,(entry,len(tab),expected_rows)
            files.append([offset,entry["filename"]]);offset+=expected_rows
    assert offset==sum(sizes[e["id"]] for e in es)==info["splits"]["train"]["num_examples"]
    write(folder/"files.json",dumps(files));start=0;todo=[]
    for e in es:
        if e["id"] in (26,29,33,34,35):todo.append((e,start,sizes[e["id"]]))
        start+=sizes[e["id"]]
    def fetch_user(args):
        e,start,n=args
        if marker(e).is_file():return
        total=e["size"]
        def read(a,b):
            for attempt in range(9):
                try:
                    with span(e,a,b,False,attempt) as r:buf=r.content
                    assert len(buf)==b-a+1
                    return buf
                except Exception:
                    if attempt==8:raise
        tail=read(total-65536,total-1);fl=struct.unpack("<I",tail[-8:-4])[0]+8
        footer=tail[-fl:] if fl<=len(tail) else read(total-fl,total-1)
        md=pq.read_metadata(io.BytesIO(b"PAR1"+footer));assert md.num_rows==n
        sparse=folder/f"{e['id']}.sparse";sha=hashlib.sha256()
        with sparse.open('wb') as f:
            f.truncate(total);f.write(b"PAR1");f.seek(total-fl);f.write(footer)
            for rg in range(md.num_row_groups):
                group=md.row_group(rg)
                col=next(group.column(i) for i in range(group.num_columns) if group.column(i).path_in_schema=="user_content")
                a=col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                for offset in range(a,a+col.total_compressed_size,4<<20):
                    buf=read(offset,min(a+col.total_compressed_size,offset+(4<<20))-1)
                    f.seek(offset);f.write(buf);sha.update(buf)
        table=pq.ParquetFile(sparse).read(columns=["user_content"]);assert len(table)==n
        users=folder/f"{e['id']}.users.parquet";pq.write_table(table,str(users)+".tmp",compression="zstd");os.replace(str(users)+".tmp",users)
        sparse.unlink()
        write(marker(e),dumps(dict(repo=e["repo"],revision=e["rev"],public_parquet=e["path"],public_size=total,rows=n,global_offset=start,public_user_chunks_sha256=sha.hexdigest(),local_arrow=str(root),user_check="native public parquet text, byte-identical local UTF-8",assistant_and_image_check="exact per-row SHA-256 from frozen full census before use")))
        print("native inputs ready",e["id"],flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(fetch_user,todo))
def fetch_rows(e,indices):
    m=json.loads(marker(e).read_text());files=json.loads((folder/"files.json").read_text())
    starts=[ent[0] for ent in files];users=pq.ParquetFile(folder/f"{e['id']}.users.parquet").read().column(0)
    for fi,sub in itertools.groupby(indices,lambda i:bisect.bisect_right(starts,m["global_offset"]+i)-1):
        with pa.memory_map(str(root/files[fi][1]),"r") as f:
            tab=pa.ipc.open_stream(f).read_all()
            for i in sub:
                j=m["global_offset"]+i-starts[fi]
                row={k:tab[k][j].as_py() for k in tab.column_names}
                if row["user_content"]!=users[i].as_py():raise IOError(("public user mismatch",e["id"],i))
                yield i,row
if __name__=="__main__":build()


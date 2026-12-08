"""Index the already SHA-verified public parquet for random-access during parallel features."""
import time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from full_io import catalog,local_path
from records import write
def path_for(e):return Path("scratch/index",f"{e['id']}-{e['sha256']}.arrow")
def run():
    es=catalog()
    for sid in (26,29,33,34,35):
        e=es[sid];src=local_path(e);dst=path_for(e)
        if dst.exists():continue
        while not Path(str(src)+".lock.json").exists():time.sleep(2)
        dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix(".partial")
        reader=pq.ParquetFile(src);seen=0
        with pa.OSFile(str(tmp),"wb") as f,pa.ipc.new_file(f,reader.schema_arrow) as out:
            for b in reader.iter_batches(batch_size=128):
                if seen%128!=0:raise ValueError("nonfinal short batch")
                out.write_batch(b);seen+=b.num_rows
        assert seen==reader.metadata.num_rows
        tmp.replace(dst);print("indexed",sid,seen,flush=True)
def ready(e):
    from local_cached_rows import marker
    return path_for(e).is_file() or marker(e).is_file()
def rows(e,indices):
    if not path_for(e).exists():
        from local_cached_rows import fetch_rows
        yield from fetch_rows(e,indices)
        return
    import itertools
    with pa.memory_map(str(path_for(e)),"r") as file:
        reader=pa.ipc.open_file(file)
        for group,subset in itertools.groupby(indices,lambda i:i//128):
            keys=list(subset);batch=reader.get_batch(group)
            result=batch.take(pa.array([i%128 for i in keys])).to_pylist()
            yield from zip(keys,result)
if __name__=="__main__":run()

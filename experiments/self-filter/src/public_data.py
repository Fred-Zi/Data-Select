import hashlib
import io
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import requests

BASE = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
POOLS = {"janus": ("QiushiSun/JanusCode-800K", "85d0a762853d98ddeca92e2de64189063809c010"),
         "vinci": ("DocTron-Hub/VinciCoder-1.6M-SFT", "974a038fb6f695e7a935112d4df430926fc468b3")}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def atomic(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(p)


def jbytes(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()


def entries(pool):
    repo, rev = POOLS[pool]
    p = Path("public") / (pool + ".tree.json")
    if not p.is_file():
        url = f"{BASE}/api/datasets/{repo}/tree/{rev}" + ("/data" if pool == "janus" else "")
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        atomic(p, r.content)
    return [e for e in json.loads(p.read_bytes()) if e["path"].endswith(".parquet")]


class Source(io.RawIOBase):
    def __init__(self, pool, entry):
        repo, rev = POOLS[pool]
        self.url = f"{BASE}/datasets/{repo}/resolve/{rev}/" + quote(entry["path"])
        self.size = entry["size"]
        self.pos = 0
        self.session = requests.Session()
        self.cache = Path("data/ranges") / entry["lfs"]["oid"]
        self.cache.mkdir(parents=True, exist_ok=True)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (self.pos if whence == 1 else self.size if whence == 2 else 0)
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = min(self.size, start+n if n >= 0 else self.size)
        if start >= end:
            return b""
        path = self.cache / f"{start}-{end}"
        if path.exists() and path.stat().st_size == end-start:
            data = path.read_bytes()
        else:
            for attempt in range(5):
                try:
                    with self.session.get(self.url, params={"sf_range":f"{start}-{end}","retry":attempt},
                               headers={"Range": f"bytes={start}-{end-1}", "Accept-Encoding":"identity"},
                               stream=True, timeout=(12,90)) as res:
                        res.raise_for_status()
                        if res.status_code != 206 or res.headers.get("Content-Range","").lower() != f"bytes {start}-{end-1}/{self.size}":
                            raise ValueError(f"unexpected range: {res.status_code} {res.headers.get('Content-Range')}")
                        data = res.content
                    if len(data) != end-start:
                        raise IOError("short read")
                    atomic(path, data)
                    break
                except Exception:
                    if attempt==4:
                        raise
                    time.sleep(1+attempt)
        self.pos=end
        return data


def inspect(pool):
    for entry in entries(pool):
        f = Source(pool,entry)
        pf = pq.ParquetFile(f)
        print(pool, entry["path"], pf.metadata.num_rows, pf.num_row_groups,
              pf.metadata.row_group(0).num_rows, pf.schema_arrow.names, flush=True)
        if entry == entries(pool)[0]:
            print(str(pf.schema_arrow)[:2000], flush=True)
            batch = next(pf.iter_batches(batch_size=1, row_groups=[0]))
            def brief(o):
                if isinstance(o, bytes): return f"bytes:{len(o)}"
                if isinstance(o, str): return o[:160]
                if isinstance(o, dict): return {k:brief(v) for k,v in o.items()}
                if isinstance(o, list): return [brief(x) for x in o[:8]]
                return o
            print("FIRST", brief(batch.to_pylist()[0]),flush=True)


if __name__ == "__main__":
    import sys
    inspect(sys.argv[1])

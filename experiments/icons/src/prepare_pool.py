"""Recover the prior visual train population from its ID ledger, without using its scores."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / "self_filter_autodl/combined"
OUT = ROOT / "manifests"
SOURCE = {"janus": ["QiushiSun/JanusCode-800K", "85d0a762853d98ddeca92e2de64189063809c010"],
          "vinci": ["DocTron-Hub/VinciCoder-1.6M-SFT","974a038fb6f695e7a935112d4df430926fc468b3"]}

def main():
    frozen = json.loads((PREVIOUS/"manifests/frozen.json").read_bytes())
    ledger = PREVIOUS/"scores/global.jsonl.gz"
    train = set()
    with gzip.open(ledger, "rt") as stream:
        for line in stream:
            train.add(bytes.fromhex(json.loads(line)["record_key"]))
    assert len(train) == frozen["N"]
    counts = Counter()
    shards = json.loads((PREVIOUS/"manifests/shards.json").read_bytes())
    for shard in shards:
        pool = shard["pool"]
        path = shard["shard_path"]
        prefix = json.dumps([*SOURCE[pool],path], ensure_ascii=False, separators=(",",":"))[:-1].encode()+b","
        coordinates = []
        for i in range(shard["nrows"]):
            key = hashlib.sha256(prefix+str(i).encode()+b"]").digest()
            if key in train:
                coordinates.append(i)
                train.remove(key)
        counts[pool] += len(coordinates)
        name = pool+"-"+Path(path).stem+".npy"
        np.save(OUT/name, np.asarray(coordinates,dtype=np.int32))
        shard.update(train_rows=len(coordinates), coordinates=name,
                     coordinates_sha256=hashlib.sha256((OUT/name).read_bytes()).hexdigest())
    assert not train and dict(counts) == frozen["pool_train"]
    with ledger.open("rb") as f: ledger_sha = hashlib.file_digest(f,"sha256").hexdigest()
    assert sum(counts.values())//10 == frozen["K"]
    data=dict(algorithm="prior visual train membership only",sources=SOURCE,
              source_ledger_sha256=ledger_sha,N=frozen["N"],K=frozen["K"],pool_train=counts,shards=shards)
    tmp = OUT/"pool.partial"
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(OUT/"pool.json")
    print(dict(counts),data["N"],data["K"],flush=True)
if __name__ == "__main__":
    main()

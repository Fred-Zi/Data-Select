"""Iterate the selected native conversations and original image bytes from copied packs."""
import gzip
import json
import struct
import zlib
from pathlib import Path

def read_payload(path,offset,nbytes):
    with Path(path).open("rb") as f:
        f.seek(offset)
        n=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(zlib.decompress(f.read(n)))
        blobs=[f.read(s) for s in header["sizes"]]
        if f.tell()-offset!=nbytes or any(len(b)!=s for b,s in zip(blobs,header["sizes"])):
            raise IOError("incomplete visual data pack")
    return header,blobs

def iter_selected(manifest,pack_directories,split="train"):
    """pack_directories may contain the original object directories or a single copied pack directory."""
    dirs=[Path(d) for d in pack_directories]
    files={}
    with gzip.open(manifest,"rt") as records:
        for line in records:
            row=json.loads(line)
            if row["split"]!=split:continue
            name=row["pack"]
            if name not in files:
                files[name]=next((d/name for d in dirs if (d/name).is_file()),None)
                if files[name] is None:raise FileNotFoundError(name)
            native,blobs=read_payload(files[name],row["offset"],row["nbytes"])
            if native["record_key"]!=row["record_key"] or len(blobs)!=row["image_count"]:raise ValueError("mismatched visual data index")
            yield dict(record_key=row["record_key"],source=row["source"],messages=native["messages"],images=blobs)

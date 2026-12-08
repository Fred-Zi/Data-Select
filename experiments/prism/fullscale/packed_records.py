"""Read previously verified native records and image bytes from read-only per-shard packs."""
import json
import sqlite3
import zlib
from pathlib import Path
import prism_data as data

class PackedRecords:
    def __init__(self, source):
        self.directory = data.ROOT/'packs'/source
        self.dbs = {}

    def get(self, i):
        shard = int(data.INDEX[i]['shard'])
        if shard not in self.dbs:
            uri = (self.directory/f'{shard:02d}.sqlite').as_uri()+'?mode=ro&immutable=1'
            self.dbs[shard] = sqlite3.connect(uri,uri=True)
        db = self.dbs[shard]
        (blob,) = db.execute('select payload from records where i=?',(int(i),)).fetchone()
        r = json.loads(zlib.decompress(blob))
        assert r['record_key']==data.key(i)
        r['images']=[db.execute('select bytes from images where hash=?',(h,)).fetchone()[0] for h in r['image_hashes']]
        return r

"""Read frozen native messages; verify each transported image against its original digest."""
import hashlib,json,os,sqlite3,time,zlib
from pathlib import Path
import prism_data as data

class Records:
    def __init__(self,source):
        self.folder=Path('/dev/shm/prism_top30')/source
        self.dbs={}
        self.active=None
        self.pack=None
        self.scratch=self.folder/'current'
        self.scratch.mkdir(parents=True,exist_ok=True)
    def use(self,part):
        if part==self.active:return
        path=self.folder/(str(part)+'.sqlite')
        while not path.exists():
            print('WAITING_FOR_IMAGE_PACK',path,flush=True)
            time.sleep(20)
        if self.pack:self.pack.close()
        self.pack=sqlite3.connect(f'file:{path}?mode=ro&immutable=1',uri=True)
        self.active=part
    def get(self,i):
        ix=data.INDEX[i];s=int(ix['shard'])
        if s not in self.dbs:
            self.dbs[s]=sqlite3.connect(f"file:{data.ROOT/data.INPUTS[s]['path']}?mode=ro&immutable=1",uri=True)
        key,payload=self.dbs[s].execute('select record_key,payload from records where source_row=?',(int(ix['row']),)).fetchone()
        r=json.loads(zlib.decompress(payload))
        assert key.hex()==r['record_key']==data.key(i)
        rows=self.pack.execute('select position,image from images where id=? order by position',(int(i),)).fetchall()
        assert len(rows)==len(r['image_hashes'])==ix['image_count']
        paths=[]
        for (j,b),expected in zip(rows,r['image_hashes']):
            assert hashlib.sha256(b).hexdigest()==expected, (r['record_key'],expected)
            path=self.scratch/str(j)
            path.write_bytes(b);paths.append(str(path))
        r['images']=paths
        return r

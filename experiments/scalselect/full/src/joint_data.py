import json,sqlite3,zlib,hashlib
from pathlib import Path
class JointRows:
    def __init__(self):
        c=sqlite3.connect('file:index/catalog.sqlite?mode=ro',uri=True)
        paths=json.loads(Path('configs/packed_paths.json').read_text())
        self.files={int(si):sqlite3.connect('file:'+p+'?mode=ro',uri=True) for si,p in paths.items() if p}
        self.meta={k:(si,b-a) for k,si,a,b in c.execute('select k,si,a,b from records where sel=1')}
        self.chosen=sorted(self.meta)
        sel=json.loads(Path('progress/selection.json').read_text());assert len(self.meta)==sum(s['K'] for s in sel.values())
        self.signature=hashlib.sha256(''.join(self.chosen).encode()).hexdigest()
    def __getitem__(self,k):
        si,count=self.meta[k]
        doc,pixels=self.files[si].execute('select doc,pixels from samples where k=?',(k,)).fetchone()
        r=json.loads(zlib.decompress(doc));pos=0;raw=[]
        for size in r.pop('byte_lengths'):
            raw.append(pixels[pos:pos+size]);pos+=size
        assert pos==len(pixels) and r['record_key']==k
        r['_image_bytes']=raw
        return r

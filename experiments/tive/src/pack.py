import collections,sqlite3,struct,json,zlib
from arrow_rows import read_row as read_arrow
from janus_rows import read_row as read_parquet
from catalog import encode
from pathlib import Path
import numpy as np
from plan import R,M,B,hashfile
def pack(stage,block,out):
    order=np.load(M/(stage+'.npy'),mmap_mode='r')[block*B:(block+1)*B]
    assert len(order)
    db=sqlite3.connect(f'file:{M}/catalog.sqlite?mode=ro',uri=True)
    files={}
    with out.open('wb') as f:
        f.write(b'TIVE01')
        for idx in order:
            name,pos,key=db.execute('select file,pos,key from samples where id=?',(int(idx),)).fetchone()
            if name not in files:files[name]=sqlite3.connect(f'file:{R}/native/{name}?mode=ro',uri=True)
            k,meta,im=files[name].execute('select key,meta,media from rows where pos=?',(pos,)).fetchone()
            assert k==key
            if im is None:
                info=json.loads(zlib.decompress(meta))
                if info['pool']=='janus':
                    row,im=read_parquet(Path(info['shard']).name,pos,info)
                else:
                    original=name.removeprefix('vinci_').removesuffix('.sqlite')+'.arrow'
                    row,im=read_arrow(original,pos,info)
                meta=zlib.compress(encode(row),1)
            f.write(struct.pack('<QII',int(idx),len(meta),len(im)));f.write(meta);f.write(im)
    for c in files.values():c.close()
    db.close()

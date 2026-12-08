"""Small pinned cache for dataset-declared placehold.co image resources."""
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlparse
from urllib.request import Request,urlopen
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2/assets/placehold')


def resolve(url):
    parsed=urlparse(url)
    if parsed.scheme not in ('http','https') or parsed.hostname!='placehold.co':return None
    ROOT.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(url.encode()).hexdigest();meta=ROOT/(key+'.json');blob=ROOT/(key+'.bin')
    if meta.exists():
        record=json.loads(meta.read_text())
        if record.get('state')=='cached' and blob.exists():
            data=blob.read_bytes()
            if hashlib.sha256(data).hexdigest()!=record['sha256']:raise ValueError('Cached asset checksum mismatch')
            return data,record
        ttl=3600 if 'HTTP Error 404' in record.get('error','') else 60
        if time.time()-record.get('fetched_at',0)<ttl:return None
    try:
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as response:
            data=response.read(2*1024*1024+1);content_type=response.headers.get('Content-Type','').split(';')[0]
        if len(data)>2*1024*1024 or not content_type.startswith('image/'):
            raise ValueError('Declared asset is not an image <=2MiB')
        record=dict(state='cached',url=url,fetched_at=time.time(),content_type=content_type,
                    sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        # Separate writers may request the same URL; identical cache receipts
        # are atomic and no partially written blob is advertised.
        temporary=blob.with_name(blob.name+'.'+str(__import__('os').getpid())+'.tmp')
        temporary.write_bytes(data);temporary.replace(blob);atomic_json(meta,record)
        return data,record
    except Exception as exc:
        atomic_json(meta,dict(state='fetch_failed',url=url,fetched_at=time.time(),error=type(exc).__name__+':'+str(exc)[:200]))
        return None

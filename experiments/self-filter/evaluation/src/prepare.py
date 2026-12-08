"""Validate the user-supplied protocol and rebuild this candidate's independent inputs."""
import hashlib,json,os,re,shutil,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
H=R.parents[1]
public=H/'res/selection_v2/evaluation/vinci_table3_20261122'
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
src=Path(sys.argv[1])
raw=src.read_bytes()
ref=R/'eval_reference';ref.mkdir(exist_ok=True)
seen=set()
for m in re.finditer(rb'^<!-- payload ([\w./-]+) (\d+) ([0-9a-f]{64}) -->\n`{5}[a-z]*\n',raw,re.M):
    name=m[1].decode(); data=raw[m.end():m.end()+int(m[2])]
    if name.endswith('.csv') and sha(data)!=m[3].decode():
        data=raw[m.end():raw.index(b'`````',m.end())]
        data=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    assert not Path(name).is_absolute() and '..' not in Path(name).parts and name not in seen and sha(data)==m[3].decode()
    seen.add(name);p=ref/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(data)
assert len(seen)==14
lock={'attachment_sha256':sha(raw),'splits':{}}
for split in ['chart600','chart1800','svg','web','plot','chem']:
    rows=json.loads((public/'inputs'/f'{split}.json').read_bytes())
    fp=[]; gen=[]; score=[]
    for row in rows:
        i=str(row['id']); im=Path(row['image']); image_hash=sha(im.read_bytes())
        dest=R/'generation/images'/image_hash
        if not dest.exists():
            try:os.link(im,dest)
            except OSError:shutil.copyfile(im,dest)
        assert '/' not in i and '..' not in i
        ref_data=Path(row['reference']).read_bytes() if split in ['chart600','chart1800','web'] else row['reference'].encode()
        prompt=row['prompt']
        fp.append([i,image_hash,sha(prompt.encode()),sha(ref_data)])
        gen.append(dict(id=i,split=split,image_sha=image_hash,prompt=prompt))
        record=dict(row,id=i,image=str(dest))
        if split in ['chart600','chart1800','web']:
            gold=R/'inputs'/split/Path(row['reference']).name;gold.parent.mkdir(exist_ok=True);gold.write_bytes(ref_data);record['reference']=str(gold)
        score.append(record)
    fp=sorted(fp,key=lambda x:x[0]); blob=b''.join((json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n').encode() for x in fp)
    expected=(ref/(split+'.fingerprints.jsonl')).read_bytes()
    assert blob==expected,split
    write(R/'generation'/f'{split}.json',gen);write(R/'inputs'/f'{split}.json',score)
    lock['splits'][split]=dict(count=len(fp),fingerprint=sha(blob))
    print(split,len(fp),flush=True)
lock['adapter_sha256']=sha((R.parent/'combined/adapters/mixed/197783/sft/adapter/adapter_model.safetensors').read_bytes())
assert lock['adapter_sha256']=='f0d6c38f40562ce8ea04f277cfdc5aacb744f790d6475fff91988e9e4c90fb4d'
write(R/'input_lock.json',lock)

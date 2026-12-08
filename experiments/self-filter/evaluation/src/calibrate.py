from concurrent.futures import ThreadPoolExecutor
from run import *
from score import isolated
def check(b):
 rows=rd(manifest(b));r=next(x for x in rows if x['id']=='117') if b=='web' else rows[0]
 gold=r['reference']
 raw=('\x60\x60\x60python\n'+Path(gold).read_text()+'\n\x60\x60\x60') if b.startswith('chart') else Path(gold).read_text() if b=='web' else 'smiles = '+repr(gold) if b=='chem' else gold
 start=time.time()
 result=isolated(b,r,raw,web_tensor=R/'web_tensors/calibration.npy' if b=='web' else None)
 if min(float(x) for x in result.values() if type(x) in (int,float))<=.98:raise ValueError((b,result))
 atomic_json(R/'calibration'/f'{b}.json',dict(id=r['id'],metrics=result,wall_s=time.time()-start))
 print(b,result,flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(check,sys.argv[1:] or COUNTS))

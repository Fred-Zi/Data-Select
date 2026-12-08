import csv,json,re,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];label=sys.argv[1];seconds=int(sys.argv[2])
def rows():
 seen={}
 for f in (R/'logs').glob('extract_*.log'):
  for k,n in re.findall(r'^([0-9]+-[0-9]+\.npz) (\d+) ',f.read_text(errors='replace'),re.M):seen[k]=int(n)
 return sum(seen.values())
n=rows();start=time.time();gpu=[[] for _ in range(3)]
while time.time()-start<seconds:
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
 for idx,u,m in csv.reader(s.splitlines()):gpu[int(idx)].append([int(u),int(m)])
 time.sleep(2)
e=time.time()-start
res=dict(mode=label,start=start,elapsed=e,first_count=n,end_count=rows(),gpu=[{'mean_util':sum(x for x,y in v)/len(v),'mean_mib':sum(y for x,y in v)/len(v),'peak_mib':max(y for x,y in v)} for v in gpu]);res['rows_s']=(res['end_count']-n)/e
(R/'logs'/('throughput_'+label+'.json')).write_text(json.dumps(res));print(res,flush=True)

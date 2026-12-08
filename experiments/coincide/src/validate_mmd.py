from pathlib import Path
import ast,json,torch,numpy as np
R=Path(__file__).resolve().parents[1]
source=R/'upstream/COINCIDE_cluster/tinyllava/eval/score/coincide/cluster_wise_prune.py'
module=ast.parse(source.read_text());module.body=[f for f in module.body if isinstance(f,ast.FunctionDef)]
exec(compile(module,str(source),'exec'))
torch.manual_seed(42);x=torch.nn.functional.normalize(torch.randn(40,160,device='cuda',dtype=torch.float64));mat=gaussian_kernel(x,x,1.)
oracle=greedy_mmd_selection(mat,11)
mean=mat.mean(1);sums=torch.zeros_like(mean);used=torch.zeros_like(mean,dtype=torch.bool);select=[]
for m in range(1,12):
 k=int((sums-m*mean).masked_fill(used,torch.inf).argmin());select.append(k);used[k]=True;sums+=mat[k]
assert list(oracle)==select
(R/'logs/mmd_check.json').write_text(json.dumps(dict(dtype='float64',seed=42,n=40,k=11,upstream_ids=oracle.tolist(),incremental_ids=select)))

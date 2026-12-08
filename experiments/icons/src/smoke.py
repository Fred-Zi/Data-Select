from worker import *
from trak.projectors import CudaProjector,ProjectionType
from peft import get_peft_model_state_dict
from tempfile import TemporaryDirectory

def run():
    stage=Path('smoke'); stage.mkdir(exist_ok=True)
    p,model,base=init('warm')
    rows=list(unpack(stage/'trial.pack'))
    params=[v for v in model.parameters() if v.requires_grad]
    assert len(params)==504
    optimizer=torch.optim.AdamW(params,lr=1.e-4,weight_decay=0.)
    adapter_initial=params[1].detach().clone()
    ptrs={x.untyped_storage().data_ptr() for x in model.parameters()}
    for _,row,blob in rows[:2]:
        entry=prep(row,blob,p)
        with offload(entry,ptrs):(loss(entry,base)/(2*entry[2])).backward()
    g=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));optimizer.step()
    assert g>0 and not torch.equal(adapter_initial,params[1])
    for mod in model.modules():
        if isinstance(mod,torch.nn.Dropout):mod.eval()
    projector=CudaProjector(grad_dim=sum(v.numel() for v in params),proj_dim=5120,seed=0,proj_type=ProjectionType.rademacher,device=torch.device('cuda:0'),max_batch_size=16)
    vec=[];stats=[];started=time.monotonic()
    for i,row,blob in rows:
        model.zero_grad(set_to_none=True);entry=prep(row,blob,p)
        with offload(entry,ptrs):
            l=loss(entry,base)/entry[2];l.backward()
        grad=torch.cat([v.grad.detach().flatten().half() for v in params])[None,:]
        raw=projector.project(grad,model_id=0).float().flatten();norm=raw.norm()
        assert torch.isfinite(norm) and norm>0
        vec.append(raw/norm)
        stats.append(dict(id=i,key=row['key'],tokens=entry[0].input_ids.shape[1],gt=entry[2],loss=float(l.detach()),projected_norm=float(norm)))
    x=torch.stack(vec);a=x[10:];b=x[:10]
    err=float(((b@a.T).mean(1) - b@a.mean(0)).abs().max())
    assert err<1e-4 and len(a)==5 and len(b)==10
    score=(b@a.T).cpu().numpy()
    votes=(score>=np.percentile(score,90,axis=0)).sum(axis=1)
    selected=np.lexsort(([r['key'] for _,r,_ in rows[:10]],-votes))[:1].tolist()
    assert len(selected)==1 and votes[selected[0]]==max(votes)
    atomic(stage/'verified.json',dict(samples=stats,warm_smoke_updates=1,updated=True,grad_norm=g,
          projected_dimensions=len(raw),input_dimensions=grad.numel(),mean_error=err,pilot_winner=rows[selected[0]][1]["key"],votes=votes.tolist(),gradient_seconds=time.monotonic()-started,model=sha(Path('configs/base_lock.json')),
          production_worker=sha(Path('src/worker.py')),peak_mib=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':run()

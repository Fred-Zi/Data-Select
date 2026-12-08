"""Single-example BF16 forwards with bounded CPU prefetch and an independent spectral stream."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import torch
from features import entropy
from full_io import NDATA

@torch.inference_mode()
def spectrum(x,stream=None,event=None):
    if stream is not None:
        with torch.cuda.stream(stream):
            stream.wait_event(event)
            x.record_stream(stream)
            return spectrum(x)
    xd=x.double()
    gram=xd@xd.T if len(x)<=NDATA else xd.T@xd
    sig=torch.linalg.eigvalsh(gram).clamp_min_(0).sqrt_()
    inf,tau=entropy(sig)
    return x[-1].view(torch.uint16).cpu().numpy(),float(inf),float(tau)

def prefetch(records,prepare,executor):
    it=iter(records)
    current=next(it,None)
    if current is None:return
    result=executor.submit(prepare,current)
    for item in it:
        ready=result.result()
        result=executor.submit(prepare,item)
        yield ready
    yield result.result()

def extract(records,prepare,forward,token_limit,depth=1):
    if not token_limit:
        for item in records:
            meta,inp,cached=prepare(item)
            yield meta,cached if cached is not None else spectrum(forward(inp))
        return
    streams=[torch.cuda.Stream() for _ in range(depth)];pending=deque();next_stream=0
    with ThreadPoolExecutor(1) as cpu,ThreadPoolExecutor(depth) as spec:
        for meta,inp,cached in prefetch(records,prepare,cpu):
            if cached is not None:
                yield meta,cached
                continue
            length=inp["input_ids"].shape[1]
            long=length>token_limit
            active_depth=1 if length<=6400 else depth
            while long and pending:
                prior,fut=pending.popleft();yield prior,fut.result()
            x=forward(inp)
            while len(pending)>=active_depth:
                prior,fut=pending.popleft();yield prior,fut.result()
            if long:
                yield meta,spectrum(x)
            else:
                event=torch.cuda.current_stream().record_event()
                pending.append((meta,spec.submit(spectrum,x,streams[next_stream],event)))
                next_stream=(next_stream+1)%depth
            del x
        while pending:
            prior,fut=pending.popleft();yield prior,fut.result()

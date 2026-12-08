"""Check streamed logical-batch gradient against the official weighted token objective."""
import json
from pathlib import Path
import torch
from public_data import atomic,jbytes

torch.manual_seed(42)
X=torch.randn(16,1536,dtype=torch.float64)
theta=torch.randn(5,dtype=torch.float64,requires_grad=True)
w=torch.randn(1536,dtype=torch.float64,requires_grad=True)
lens=torch.arange(2,18)
design=torch.randn(16,17,5,dtype=torch.float64)
labels=torch.randn(16,17,dtype=torch.float64)
mask=torch.arange(17)[None,:]<lens[:,None]
def sums():
    return (((design@theta-labels)**2)*mask).sum(-1)
weights=16*(X@w).softmax(0)
objective=(weights*sums()).sum()/lens.sum()
ref=torch.autograd.grad(objective,(theta,w))
weights=16*(X@w).softmax(0)
loss=sums()
for i in range(16):
    (weights[i].detach()*loss[i]/lens.sum()).backward(retain_graph=True)
(weights*loss.detach()).sum().div(lens.sum()).backward()
errors=[float((theta.grad-ref[0]).abs().max()),float((w.grad-ref[1]).abs().max())]
assert max(errors)<1e-11
atomic("logs/weighted_gradient_equivalence.json",jbytes({"test":"numerical gradient unit test, not training evidence","batch":16,"dtype":"float64","max_error_model_scorer":errors}))

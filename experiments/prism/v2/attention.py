"""Exact eager causal attention in query blocks, retaining only required visual weights."""
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
class ChunkedAttention:
 def __init__(self,chunk=128):self.chunk=chunk;self.user=[];self.vision=[];self.weights=None;self.validation=None
 def __call__(self,module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
  assert not module.training and dropout==0
  from transformers.integrations.sdpa_attention import sdpa_attention_forward
  result,_=sdpa_attention_forward(module,query,key,value,attention_mask,dropout=dropout,scaling=scaling,**kwargs)
  if not self.user or not self.vision:self.weights=None;return result,None
  k=repeat_kv(key,module.num_key_value_groups);acc=None;keyidx=torch.arange(k.shape[-2],device=k.device)
  for start in range(0,len(self.user),self.chunk):
   positions=self.user[start:start+self.chunk];w=(query[:,:,positions]@k.transpose(-2,-1))*scaling
   if attention_mask is not None:w=w+attention_mask[:,:,positions,:k.shape[-2]]
   else:
    pos=torch.tensor(positions,device=k.device);w.masked_fill_(keyidx[None,:]>pos[:,None],torch.finfo(query.dtype).min)
   w=torch.softmax(w,dim=-1,dtype=torch.float32).to(query.dtype)
   a=w[:,:,:,self.vision].float().sum((0,1,2));acc=a if acc is None else acc+a
  self.weights=acc/(query.shape[1]*len(self.user)) if acc is not None else None
  if self.validation is None and query.shape[-2]<=2048 and self.user and self.vision:
   from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward
   mask=attention_mask
   if mask is None:
    n=query.shape[-2];mask=torch.zeros((1,1,n,n),device=query.device,dtype=query.dtype);mask.masked_fill_(torch.triu(torch.ones(n,n,device=query.device,dtype=torch.bool),1),torch.finfo(query.dtype).min)
   ref,weights=eager_attention_forward(module,query,key,value,mask,scaling=scaling,dropout=0.)
   avg=weights[0].float().mean(0)[self.user][:,self.vision].mean(0);err=float((avg-self.weights).abs().max());output_err=float((ref-result).float().abs().max());assert err<1e-5 and output_err<.05,(err,output_err)
   def selected(a):
    p=a/a.sum();order=torch.argsort(p,descending=True,stable=True);n=min(len(order),max(1,int((p[order].cumsum(0)<=.9).sum())+1));return order[:n].tolist()
   assert selected(avg)==selected(self.weights)
   self.validation={'attention_max_abs_error':err,'output_max_abs_error':output_err,'attention90_ids_equal':True,'sequence_length':query.shape[-2],'query_chunk':self.chunk}
  return result,None

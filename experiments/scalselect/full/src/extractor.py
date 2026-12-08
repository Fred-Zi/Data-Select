from inputs import *
from transformers import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb,repeat_kv
import sys,time, numpy as np,importlib.util
torch.manual_seed(42);model=None
class Done(Exception):pass
@torch.inference_mode()
def extract(r,reference,prepared=None,active_model=None):
 net=model if active_model is None else active_model
 x,q,vis,a,b,_=prepare(r,True) if prepared is None else prepared;x=x.to('cuda');assert len(q) and len(vis)
 holder={}; layer=net.model.language_model.layers[0];vi=torch.tensor(vis,device='cuda');qi=torch.tensor(q,device='cuda')
 def capture(att,args,kw):
  h=kw['hidden_states'];shape=(*h.shape[:-1],-1,att.head_dim)
  Q=att.q_norm(att.q_proj(h).view(shape)).transpose(1,2);K=att.k_norm(att.k_proj(h).view(shape)).transpose(1,2)
  Q,K=apply_rotary_pos_emb(Q,K,*kw['position_embeddings']);K=repeat_kv(K,att.num_key_value_groups)
  result=torch.zeros(len(vis),device='cuda')
  ix=torch.arange(h.shape[1],device='cuda')
  for chunk in qi.split(32):
   z=(Q[:,:,chunk]@K.transpose(-1,-2))*att.scaling
   z.masked_fill_(ix[None,:]>chunk[:,None],-torch.inf)
   result+=z.softmax(-1,dtype=torch.float32).to(Q.dtype).index_select(-1,vi).float().mean(dim=(0,1)).sum(0)
  holder['mass']=result/len(q)
 def stop(module,args,output):
  holder['hid']=output[0,vi].float();raise Done()
 handle=layer.self_attn.register_forward_pre_hook(capture,with_kwargs=True);end=layer.register_forward_hook(stop)
 try:
  try:net.model(**x,use_cache=False)
  except Done:pass
 finally:handle.remove();end.remove()
 def choose(m):
  prob=m/m.sum();sv,idx=prob.sort(descending=True,stable=True);k=min(len(idx),int((sv.cumsum(0)<=0.9).sum())+1);return idx[:k],float(sv[:k].sum())
 sel,cum=choose(holder['mass']);feat=holder['hid'][sel].mean(0)
 audit={'seq':int(x.input_ids.shape[1]),'query_count':len(q),'first_last_query':[q[0],q[-1]],'visual_range':[vis[0],vis[-1]],'grid':x.image_grid_thw.tolist(),'kept':sel.tolist(),'mass':cum}
 if reference:
  # Real first decoder layer, eager reference; stop before the DeepStack addition.
  old=layer.self_attn.config._attn_implementation; layer.self_attn.config._attn_implementation='eager'
  def save(att,args,out):holder['reference']=out[1][0].float().mean(0)[qi][:,vi].mean(0)
  h1=layer.self_attn.register_forward_hook(save);h2=layer.register_forward_hook(stop)
  try:
   try:net.model(**x,use_cache=False)
   except Done:pass
  finally:h1.remove();h2.remove();layer.self_attn.config._attn_implementation=old
  z=holder['reference'];idx,_=choose(z);audit.update(attn_max_error=float((z-holder['mass']).abs().max()),reference_id_agreement=idx.tolist()==sel.tolist(),reference_feature_cosine=float(torch.nn.functional.cosine_similarity(holder['hid'][idx].mean(0),feat,dim=0)))
  assert audit['attn_max_error']<1e-3 and audit['reference_feature_cosine']>.995,audit
 return feat.cpu().numpy(),audit

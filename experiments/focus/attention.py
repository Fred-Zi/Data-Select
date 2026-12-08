"""Read-only hooks compute selected attention rows; model keeps native SDPA.

Projection, per-head Q/K normalization, actual multidimensional RoPE and GQA
match the installed Qwen3-VL implementation. No KV cache or padding batching.
"""
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv, rotate_half


class QueryAttention:
    def __init__(self, query_positions, key_positions=None, reference=False,query_chunk_size=64):
        self.queries = list(query_positions)
        self.keys = key_positions
        self.reference = reference
        if query_chunk_size<=0:raise ValueError('Query chunk size must be positive')
        self.query_chunk_size=query_chunk_size
        self.rows = {}
        self.errors = {}
        self.handles = []
        self._pending = {}

    def before(self, module, args, kwargs):
        h = kwargs.get('hidden_states', args[0] if args else None)
        emb = kwargs.get('position_embeddings', args[1] if len(args) > 1 else None)
        if kwargs.get('past_key_values') is not None or h.shape[0] != 1:
            raise ValueError('QueryAttention supports uncached batch size 1 only')
        cos, sin = emb
        index = torch.as_tensor(self.queries, device=h.device, dtype=torch.long)
        shape_q = (1, h.shape[1], -1, module.head_dim)
        shape_k = (1, h.shape[1], -1, module.head_dim)
        # Keep the original GEMM shape: projecting only one row can select a
        # different bf16 kernel and noticeably change the rounded Q states.
        q = module.q_norm(module.q_proj(h).view(shape_q)).transpose(1, 2)
        k = module.k_norm(module.k_proj(h).view(shape_k)).transpose(1, 2)
        q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
        k = k * cos.unsqueeze(1) + rotate_half(k) * sin.unsqueeze(1)
        k = repeat_kv(k, module.num_key_value_groups)
        # Native SDPA uses float accumulation. Keep scoring dot products and
        # softmax in float32, avoiding shape-dependent bf16 logit rounding.
        mask = kwargs.get('attention_mask', args[2] if len(args) > 2 else None)
        rows=[];reference_rows=[];keys=k.float().transpose(2,3)
        if mask is not None and mask.ndim!=4:raise ValueError('Expected additive 4-D attention mask')
        for start in range(0,len(index),self.query_chunk_size):
            chunk=index[start:start+self.query_chunk_size]
            logits=torch.matmul(q[:,:,chunk].float(),keys)*module.scaling
            if mask is not None:
                selected=mask[:,:,chunk,:k.shape[-2]]
                if selected.dtype==torch.bool:
                    logits=logits.masked_fill(~selected,torch.finfo(logits.dtype).min)
                else:logits=logits+selected
            else:
                future=torch.arange(k.shape[-2],device=h.device)[None,:]>chunk[:,None]
                logits=logits.masked_fill(future[None,None],torch.finfo(logits.dtype).min)
            weights=torch.softmax(logits,dim=-1,dtype=torch.float32)
            if self.reference:reference_rows.append(weights.detach())
            selected=weights if self.keys is None else weights[...,self.keys]
            rows.append(selected.float().mean(dim=1)[0].cpu())
            del logits,weights,selected
        if self.reference:self._pending[module.layer_idx]=torch.cat(reference_rows,dim=2)
        self.rows[module.layer_idx]=torch.cat(rows,dim=0)

    def after(self, module, args, output):
        expected = output[1]
        if expected is None:
            raise ValueError('Reference verification requires eager attention weights')
        expected = expected[:, :, self.queries]
        got = self._pending.pop(module.layer_idx)
        delta = (got.float() - expected.float()).abs()
        self.errors[module.layer_idx] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()))

    def attach(self, model, layers=None):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention
        for module in model.modules():
            if isinstance(module, Qwen3VLTextAttention) and (layers is None or module.layer_idx in layers):
                self.handles.append(module.register_forward_pre_hook(self.before, with_kwargs=True))
                if self.reference:
                    self.handles.append(module.register_forward_hook(self.after))
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

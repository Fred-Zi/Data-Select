"""Independent GPU verification of extraction with GQA, masking and 3-D RoPE."""
import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention, Qwen3VLTextRotaryEmbedding
from transformers import Qwen3VLTextConfig
from attention import QueryAttention
from runtime import atomic_json


def main():
    import transformers.models.qwen3_vl.modeling_qwen3_vl as modeling
    original_eager=modeling.eager_attention_forward
    def float_eager(module,query,key,value,attention_mask,**kwargs):
        output,weights=original_eager(module,query.float(),key.float(),value.float(),
                        None if attention_mask is None else attention_mask.float(),**kwargs)
        return output.to(value.dtype),weights
    modeling.eager_attention_forward=float_eager
    torch.manual_seed(42)
    torch.set_num_threads(2)
    results = []
    for dtype in (torch.float32, torch.bfloat16):
        config = Qwen3VLTextConfig(hidden_size=256, intermediate_size=512,
                                  num_attention_heads=8, num_key_value_heads=2,
                                  head_dim=32, num_hidden_layers=1,
                                  rope_parameters={'rope_type':'default', 'rope_theta':10000., 'mrope_section':[6,5,5]})
        config._attn_implementation = 'eager'
        model = Qwen3VLTextAttention(config, layer_idx=0).to(device='cuda', dtype=dtype).eval()
        h = torch.randn(1, 137, 256, device='cuda', dtype=dtype)
        rope = Qwen3VLTextRotaryEmbedding(config, device='cuda')
        positions = torch.arange(137, device='cuda').view(1, 1, -1).expand(3, 1, -1).clone()
        positions[1, :, 20:40] = 7
        positions[2, :, 20:40] = torch.arange(20, device='cuda')
        emb = rope(h, positions)
        mask = torch.full((137,137),torch.finfo(dtype).min,device='cuda',dtype=dtype).triu(1)[None,None]
        # Cross chunk boundaries, including queries before the visual span.
        queries=[136,41,0]+list(range(3,130))
        collector = QueryAttention(queries, list(range(20, 40)), reference=True,query_chunk_size=17).attach(model)
        try:
            with torch.inference_mode():
                model(hidden_states=h, position_embeddings=emb, attention_mask=mask)
        finally:
            collector.close()
        error = collector.errors[0]
        tolerance = 1e-6
        assert error['max_abs'] <= tolerance, (dtype,error)
        results.append(dict(dtype=str(dtype),queries=len(queries),query_chunk_size=17, **error))
    atomic_json('/storage/zjs/res/selection_v2/reports/attention_unit_validation.json', dict(state='passed', tests=results))
    print(results, flush=True)


if __name__ == '__main__':
    main()

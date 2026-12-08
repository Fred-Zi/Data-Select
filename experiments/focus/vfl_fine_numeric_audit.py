"""Investigate shape-dependent BF16 heads without changing the frozen scorer."""
from pathlib import Path
import torch
import torch.nn.functional as F
from vfl_fine_gpu import FineVFL, ROOT, read, sha
from runtime import atomic_json


def main():
    vfl=FineVFL()
    pair=read(ROOT/'test_manifest.json')['pairs'][0]
    code=Path(pair['a']['code']).read_text()[:pair['a']['attribute_span'][1]]
    x,cs,ce,pos=vfl.inputs(pair['a']['image'],pair['task'],code)
    ids=x['input_ids'][0,cs:ce]
    base=vfl.forward(x,cs,ce,pos,capture_all=True)
    custom=vfl.score(base['hidden'][35],ids.tolist(),0)
    final_states={}
    def capture(module,args,out):final_states['all']=out.detach().clone()
    handle=vfl.lm.norm.register_forward_hook(capture)
    with torch.inference_mode():full=vfl.model(**x,use_cache=False).logits[0].float()
    handle.remove()
    index=torch.arange(cs-1,ce-1,device=vfl.device)
    with torch.inference_mode():selected=vfl.model(**x,use_cache=False,logits_to_keep=index).logits[0].float()
    def measure(lg):
        lp=lg.log_softmax(-1).gather(1,ids[:,None])[:,0]
        return dict(sum_logprob=float(lp.sum()),token_logprobs=lp.cpu().tolist(),argmax=lg.argmax(-1).cpu().tolist())
    with torch.inference_mode():
        local_hidden=vfl.lm.norm(base['hidden'][35][:,:-1])
        direct_hidden=final_states['all'][:,cs-1:ce-1]
        hidden_error=float((local_hidden-direct_hidden).abs().max())
        # FP32 reference samples only expected/argmax entries, keeping memory bounded.
        # These token rows of the same weight matrix avoid a full FP32 vocabulary copy.
        token_set=torch.unique(torch.cat([ids,full[cs-1:ce-1].argmax(-1),selected.argmax(-1)]))
        weights=vfl.model.lm_head.weight[token_set].float()
        subset_local=F.linear(local_hidden.float(),weights)[0]
        subset_full=F.linear(final_states['all'].float(),weights)[0,cs-1:ce-1]
        fp32_subset_error=float((subset_local-subset_full).abs().max())
        head_selected=vfl.model.lm_head(local_hidden).float()[0]
    direct=measure(full[cs-1:ce-1]);matched=measure(selected);head=measure(head_selected)
    result=dict(state='diagnosed' if hidden_error==0 and abs(custom['sum_logprob']-matched['sum_logprob'])<.01 else 'unresolved',
        pair=pair['id'],code_tokens=len(ids),custom=custom,direct_full_head=direct,
        matched_shape_model_head=matched,recomputed_local_head=head,
        final_normalized_hidden_max_error=hidden_error,fp32_subset_projection_max_error=fp32_subset_error,
        max_full_vs_selected_logit_error=float((full[cs-1:ce-1]-selected).abs().max()),
        max_full_vs_selected_target_logprob_error=max(abs(a-b) for a,b in zip(direct['token_logprobs'],matched['token_logprobs'])),
        argmax_disagreements=sum(a!=b for a,b in zip(direct['argmax'],matched['argmax'])),
        torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),
        original_scorer_sha256=sha(Path(__file__).with_name('vfl_fine_gpu.py')),
        interpretation='If final hidden states match and selected-head reference matches the scorer, the mismatch is BF16 projection shape rounding, not causal indexing.')
    atomic_json(ROOT/'numeric_audit.json',result)
    print({k:v for k,v in result.items() if k not in ['custom','direct_full_head','matched_shape_model_head','recomputed_local_head']},flush=True)
    assert result['state']=='diagnosed',result


if __name__=='__main__':main()

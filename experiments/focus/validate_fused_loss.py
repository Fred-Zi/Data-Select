"""Tiny Qwen3-VL native-vs-Liger loss/gradient equivalence, no corpus data."""
import copy
import time
import torch
from transformers import Qwen3VLConfig,Qwen3VLForConditionalGeneration
from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_vl
from runtime import atomic_json


def main():
    torch.set_num_threads(4);torch.manual_seed(42);started=time.time()
    config=Qwen3VLConfig.from_pretrained('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True)
    text=config.text_config
    text.hidden_size=128;text.intermediate_size=256;text.num_hidden_layers=2
    text.num_attention_heads=4;text.num_key_value_heads=2;text.head_dim=32;text.vocab_size=512
    text.rope_parameters['mrope_section']=[4,6,6]
    vision=config.vision_config
    vision.depth=2;vision.hidden_size=64;vision.intermediate_size=128;vision.num_heads=4
    vision.out_hidden_size=128;vision.deepstack_visual_indexes=[]
    config._attn_implementation='sdpa'
    results=[]
    for dtype in [torch.float32,torch.bfloat16]:
        model=Qwen3VLForConditionalGeneration(copy.deepcopy(config)).to(device='cuda',dtype=dtype).train()
        ids=torch.randint(0,512,(1,37),device='cuda');labels=ids.clone();labels[:,:11]=-100
        attention=torch.ones_like(ids)
        original=model(input_ids=ids,attention_mask=attention,labels=labels,use_cache=False)
        original.loss.backward()
        expected_loss=original.loss.detach().float()
        expected={n:p.grad.detach().float().clone() for n,p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        apply_liger_kernel_to_qwen3_vl(model=model,rope=False,rms_norm=False,swiglu=False)
        fused=model(input_ids=ids,attention_mask=attention,labels=labels,use_cache=False)
        assert fused.logits is None,'Fused loss unexpectedly materializes full logits'
        fused.loss.backward()
        grad_error=max((p.grad.float()-expected[n]).abs().max().item() for n,p in model.named_parameters() if n in expected)
        grad_scale=max(g.abs().max().item() for g in expected.values())
        loss_error=abs(float(fused.loss.detach())-float(expected_loss))
        tolerance=2e-5 if dtype==torch.float32 else .035
        assert loss_error<tolerance,(dtype,loss_error)
        assert grad_error/max(grad_scale,1e-12)<tolerance,(dtype,grad_error,grad_scale)
        # Swift compacts supervised logits and passes the whole accumulated
        # batch's token count. Check both the shift and that denominator.
        model.zero_grad(set_to_none=True)
        mask=(labels!=-100)[0]
        compact_labels=torch.nn.functional.pad(labels[:,mask],(1,0),value=-100)
        keep=torch.nn.functional.pad(mask[1:],(0,1),value=True)
        denominator=int((labels!=-100).sum())*3
        compact=model(input_ids=ids,attention_mask=attention,labels=compact_labels,
                      logits_to_keep=keep,num_items_in_batch=denominator,use_cache=False)
        compact.loss.backward()
        compact_loss_error=abs(float(compact.loss.detach())-float(expected_loss)/3)
        compact_grad_error=max((p.grad.float()-expected[n]/3).abs().max().item()
                               for n,p in model.named_parameters() if n in expected)
        assert compact_loss_error<tolerance,(dtype,compact_loss_error)
        assert compact_grad_error/(grad_scale/3)<tolerance,(dtype,compact_grad_error,grad_scale)
        results.append(dict(dtype=str(dtype),native_loss=float(expected_loss),fused_loss=float(fused.loss.detach()),
                            absolute_loss_error=loss_error,max_relative_gradient_error=grad_error/grad_scale,
                            compact_shift_and_accumulation_denominator_verified=True,
                            compact_loss_error=compact_loss_error,
                            compact_relative_gradient_error=compact_grad_error/(grad_scale/3)))
        del model,original,fused,expected;torch.cuda.empty_cache()
    report=dict(state='passed',scope='tiny_text_only_Qwen3VL_no_corpus',results=results,
        patch='Liger fused_linear_cross_entropy only; native RoPE/RMSNorm/SwiGLU',
        full_multimodal_training_validation_pending=True,elapsed_seconds=time.time()-started)
    atomic_json('/storage/zjs/res/selection_v2/reports/fused_loss_equivalence.json',report)
    print(report,flush=True)


if __name__=='__main__':main()

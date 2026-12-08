"""Bounded real-data GraNd scoring: full parameter gradients, no LoRA proxy."""
import gc
import json
import math
from pathlib import Path
import time
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from baseline_smoke_features_20261104 import MODEL, OUT as OLD
from baseline_smoke_self_filter_20261104 import token_loss
from image_budget import configure
from runtime import atomic_json

OUT = Path('/storage/zjs/res/selection_v2/baseline_completion_20261105')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    started = time.time()
    samples = json.loads((OLD/'manifest.json').read_text())['examples']
    processor = configure(AutoProcessor.from_pretrained(MODEL, local_files_only=True))
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa', local_files_only=True)
    base.train()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    for module in base.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    rows = []
    for sample in samples:
        tick = time.time()
        base.zero_grad(set_to_none=True)
        summed, count = token_loss(base, processor, sample)
        loss = summed/count
        assert torch.isfinite(loss)
        loss.backward()
        norm2 = 0.
        numel = 0
        for parameter in base.parameters():
            if parameter.grad is not None:
                norm2 += parameter.grad.float().square().sum(dtype=torch.float64).item()
                numel += parameter.numel()
        norm = math.sqrt(norm2)
        assert math.isfinite(norm) and norm > 0
        row = dict(id=sample['id'], key=sample['key'], dataset=sample['dataset'],
                   task=sample['task'], full_tokens=sample['frozen_full_tokens'],
                   nll=float(loss.detach()), norm=norm, parameters_with_gradient=numel,
                   seconds=time.time()-tick)
        rows.append(row)
        print(json.dumps(row), flush=True)
        atomic_json(OUT/'grand.json', dict(state='running', results=rows))
        base.zero_grad(set_to_none=True)
        del summed, loss
        gc.collect()
        torch.cuda.empty_cache()
    selection = {}
    for dataset in ['janus', 'vinci']:
        pool = [r for r in rows if r['dataset'] == dataset]
        budget = int(.1*len(pool))
        selected = sorted(pool, key=lambda r: (-r['norm'], r['id']))[:budget]
        assert len({r['id'] for r in selected}) == budget
        selection[dataset] = dict(candidate_count=len(pool), budget=budget,
                                  selected_ids=[r['id'] for r in selected])
    atomic_json(OUT/'grand_selected.json', selection)
    atomic_json(OUT/'grand.json', dict(state='completed', results=rows, selection=selection,
        seconds=time.time()-started, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
        variant='GraNd-Qwen3-pretrained-single-checkpoint',
        contract='L2 norm of full participating parameter gradient of mean supervised answer next-token NLL; largest first',
        caveats=['40 bounded smoke candidates, not the complete production pool',
                 'one pretrained checkpoint; no early-training multi-seed ensemble',
                 'BF16 forward/backward; FP32 squared gradients accumulated FP64'],
        no_test_data_used=True, original_training_untouched=True))


if __name__ == '__main__':
    main()

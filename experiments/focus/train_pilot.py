"""One synthetic optimizer update under the proposed LoRA protocol."""
import time
import argparse
import json
from pathlib import Path
import traceback
import torch
from runtime import atomic_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-length',type=int,choices=[8192,16384,32768],default=8192)
    parser.add_argument('--dataset',default='/storage/zjs/data/selection_v2_synthetic_pilot/train.jsonl')
    parser.add_argument('--output-dir',default='/storage/zjs/res/selection_v2/pilots/sft_synthetic_adamw095')
    parser.add_argument('--report',default='/storage/zjs/res/selection_v2/reports/training_pilot.json')
    parser.add_argument('--fused-loss',action='store_true',help='Only patch fused linear CE; keep native attention and norms')
    args=parser.parse_args()
    provenance=json.loads((Path(args.dataset).parent/'provenance.json').read_text())
    assert provenance['purpose']=='synthetic_memory_and_optimizer_smoke_test_only' and provenance['corpus_samples_used']==0
    assert all(x['estimated_length']<=args.max_length for x in provenance['lengths'])
    if args.fused_loss:
        equivalence=json.loads(Path('/storage/zjs/res/selection_v2/reports/fused_loss_equivalence.json').read_text())
        assert equivalence['state']=='passed'
        from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_vl
        apply_liger_kernel_to_qwen3_vl(rope=False,rms_norm=False,swiglu=False)
    from swift.pipelines import sft_main
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    argv=['--model','/storage/zjs/modelhub/Qwen3-VL-8B-Instruct','--model_type','qwen3_vl',
          '--dataset',args.dataset,
          '--split_dataset_ratio','0','--strict','true','--truncation_strategy','delete',
          '--tuner_type','lora','--lora_rank','16','--lora_alpha','32','--lora_dropout','0.05',
          '--target_modules','all-linear','--freeze_vit','true','--freeze_aligner','true',
          '--max_length',str(args.max_length),'--max_pixels','1048576','--attn_impl','sdpa',
          '--per_device_train_batch_size','1','--gradient_accumulation_steps','16',
          '--max_steps','1','--learning_rate','1e-4','--lr_scheduler_type','cosine',
          '--num_train_epochs','2','--optim','adamw_torch_fused','--adam_beta1','0.9','--adam_beta2','0.95',
          '--warmup_steps','0','--weight_decay','0.1','--max_grad_norm','1.0',
          '--bf16','true','--gradient_checkpointing','true','--dataloader_num_workers','0',
          '--save_strategy','no','--eval_strategy','no','--report_to','none','--logging_steps','1',
          '--seed','42','--output_dir',args.output_dir,
          '--add_version','false']
    report=dict(purpose='synthetic_training_feasibility_only',corpus_samples_used=0,argv=argv,max_length=args.max_length,
                loss_implementation='liger_fused_linear_ce_only' if args.fused_loss else 'native_full_logits_ce')
    try:
        result=sft_main(argv)
        report.update(state='passed',result=str(result)[-4000:])
    except Exception as exc:
        report.update(state='failed',error=type(exc).__name__+':'+str(exc)[:1500])
        traceback.print_exc()
        raise
    finally:
        report.update(elapsed_seconds=time.time()-start,
                      peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
        atomic_json(args.report,report)


if __name__=='__main__':main()

"""Vinci visible Focus L17..20 LoRA; original Random SFT arguments unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

from runtime import atomic_json, disk_reserve_gib
from image_budget import configure_training_environment
from native_train_data import NativeRows, EncodedRows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    out = Path(manifest['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    assert manifest['dataset'] == 'vinci' and manifest['fraction'] == 0.1
    assert manifest['arm'] in ['top', 'bottom'] and manifest['layers'] == [17,18,19,20]
    assert manifest['method'] == f"Visible-Focus-{manifest['arm'].title()}-L17-20-Controlled-10pct"
    assert hashlib.sha256(Path(manifest['selection_protocol']).read_bytes()).hexdigest() == manifest['selection_protocol_sha256']
    assert hashlib.sha256(Path(manifest['selection_summary']).read_bytes()).hexdigest() == manifest['selection_summary_sha256']
    summary = json.loads(Path(manifest['selection_summary']).read_text())
    assert summary['state'] == 'completed' and summary['supported_records'] > 0
    assert summary['per_arm_records'] == manifest['records'] == 132884
    assert manifest['records'] == manifest['pool_records']//10
    policy=json.loads(Path('/storage/zjs/code/selection_v2/resource_policy.json').read_text())
    assert policy['allowed_training_fraction'] == manifest['fraction']
    assert hashlib.sha256(Path(manifest['ids']).read_bytes()).hexdigest() == manifest['ids_sha256']
    validation = json.loads((args.manifest.parent/'native_loader_validation.json').read_text())
    assert validation['state'] == 'passed'
    assert validation['manifests'][manifest['arm']] == hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    assert validation['selection_protocol_sha256'] == manifest['selection_protocol_sha256']
    assert validation['training_protocol_sha256'] == hashlib.sha256(Path(manifest['training_protocol']).read_bytes()).hexdigest()
    for name, digest in validation['scripts'].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest
    base_validation = json.loads(Path('/storage/zjs/res/selection_v2/reports/training_protocol_validation.json').read_text())
    assert base_validation['state'] == 'passed'
    configure_training_environment()
    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_vl
    apply_liger_kernel_to_qwen3_vl(rope=False, rms_norm=False, swiglu=False)
    from swift.pipelines.train.sft import SwiftSft
    from transformers import TrainerCallback
    import torch
    assert torch.cuda.get_device_properties(0).total_memory >= 47*2**30, 'Frozen32K protocol requires calibrated48GB RTX4090'

    report_path = out/'execution_status.json'
    started = time.time()

    def reserve(extra=0):
        if shutil.disk_usage(out).free < (disk_reserve_gib()+extra)*2**30:
            raise RuntimeError('Training disk reserve reached; preserve existing files and stop')

    class Progress(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            reserve(4)

        def on_log(self, args, state, control, logs=None, **kwargs):
            atomic_json(report_path, dict(state='training',dataset=manifest['dataset'],
                method=manifest['method'],global_step=state.global_step,max_steps=state.max_steps,
                epoch=state.epoch,logs=logs,elapsed_seconds=time.time()-started,
                disk_reserve_gib=disk_reserve_gib(),corpus_records=len(rows)))

        def on_save(self, args, state, control, **kwargs):
            reserve()
            atomic_json(out/'latest_checkpoint.json', dict(step=state.global_step,
                directory=str(out/f'checkpoint-{state.global_step}'),optimizer_and_rng_required=True))

    rows = NativeRows(args.manifest)
    assert len(rows) == manifest['records']

    class Pipeline(SwiftSft):
        def _prepare_dataset(self):
            encoded = EncodedRows(rows, self.template)
            encoded[0]  # actual image grid, exact length and final-answer supervision
            self.train_msg['train_dataset'] = dict(records=len(encoded),manifest=str(args_manifest))
            return encoded, None

        def train(self, trainer):
            # Swift already supplies callbacks in Trainer.__init__; add ours after construction.
            trainer.add_callback(Progress())
            return super().train(trainer)

    args_manifest = args.manifest
    argv = ['--model','/storage/zjs/modelhub/Qwen3-VL-8B-Instruct','--model_type','qwen3_vl',
        '--dataset',str(args.manifest),'--split_dataset_ratio','0','--lazy_tokenize','true',
        '--strict','true','--truncation_strategy','delete','--loss_scale','last_round',
        '--tuner_type','lora','--lora_rank','16','--lora_alpha','32','--lora_dropout','0.05',
        '--target_modules','all-linear','--freeze_vit','true','--freeze_aligner','true',
        '--max_length','32768','--attn_impl','sdpa','--per_device_train_batch_size','1',
        '--gradient_accumulation_steps','16','--num_train_epochs','2','--learning_rate','1e-4',
        '--lr_scheduler_type','cosine','--warmup_ratio','0.03','--optim','adamw_torch_fused',
        '--adam_beta1','0.9','--adam_beta2','0.95','--weight_decay','0.1','--max_grad_norm','1',
        '--bf16','true','--gradient_checkpointing','true','--dataloader_num_workers','0',
        '--save_strategy','steps','--save_steps','500','--save_total_limit','2',
        '--save_only_model','false','--eval_strategy','no','--report_to','none',
        '--logging_steps','10','--seed','42','--data_seed','42','--output_dir',str(out),
        '--add_version','false','--remove_unused_columns','false']
    assert not list(out.glob('checkpoint-*')), 'Use explicit validated full-state resume for existing runs'
    reserve(4)
    atomic_json(out/'launch.json', dict(state='starting',manifest=manifest,argv=argv,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        validation=validation,disk_reserve_gib=disk_reserve_gib(),started_at=started))
    try:
        Pipeline(argv).main()
    except Exception as exc:
        atomic_json(report_path,dict(state='failed',error=repr(exc),elapsed_seconds=time.time()-started))
        traceback.print_exc()
        raise
    else:
        atomic_json(report_path,dict(state='completed',records=len(rows),epochs=2,
            elapsed_seconds=time.time()-started,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == '__main__':
    main()

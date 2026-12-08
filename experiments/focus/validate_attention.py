"""GPU correctness gate before production extraction; short eager reference."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from image_budget import configure,verify

from attention import QueryAttention
from focus import image_mapping
from runtime import atomic_json, update_protocol

MODEL = '/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
OUT = Path('/storage/zjs/res/selection_v2/reports/attention_validation.json')


def main():
    # Independent full eager reference with float32 QK/softmax. BF16 logit
    # rounding depends on the GEMM shape and is not our scoring definition.
    import transformers.models.qwen3_vl.modeling_qwen3_vl as modeling
    original_eager = modeling.eager_attention_forward
    def float_eager(module, query, key, value, attention_mask, **kwargs):
        if not isinstance(module, modeling.Qwen3VLTextAttention):
            return original_eager(module, query, key, value, attention_mask, **kwargs)
        output, weights = original_eager(module, query.float(), key.float(), value.float(),
               None if attention_mask is None else attention_mask.float(), **kwargs)
        return output.to(value.dtype), weights
    modeling.eager_attention_forward = float_eager
    torch.set_num_threads(4)
    start = time.time()
    processor = configure(AutoProcessor.from_pretrained(MODEL, local_files_only=True))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation='eager',
        device_map={'': 'cuda'}, local_files_only=True).eval()
    image = Image.new('RGB', (160, 96), 'white')
    ImageDraw.Draw(image).rectangle((20, 15, 90, 60), fill='blue')
    cases = [
        [{'type': 'image', 'image': image}, {'type': 'text', 'text': 'Reproduce this image as SVG.'}],
        [{'type': 'text', 'text': 'Compare both images and reproduce the second as SVG.'},
         {'type': 'image', 'image': image}, {'type': 'image', 'image': image}],
    ]
    reports = []
    for case in cases:
        messages = [{'role': 'user', 'content': case}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [part['image'] for part in case if part['type'] == 'image']
        inputs = processor(text=[text], images=images, return_tensors='pt');verify(inputs);inputs=inputs.to('cuda')
        ids = inputs['input_ids'][0].cpu().numpy()
        mm = inputs.get('mm_token_type_ids')
        maps = image_mapping(ids, inputs['image_grid_thw'].cpu().numpy(), model.config.image_token_id,
                             model.config.vision_config.spatial_merge_size,
                             None if mm is None else mm[0].cpu().numpy())
        query = int(torch.nonzero(inputs['attention_mask'][0])[-1])
        positions = np.concatenate([m['positions'] for m in maps]).tolist()
        assert query > max(positions), 'Query must see every image'
        collector = QueryAttention([query], positions, reference=True).attach(model)
        try:
            with torch.inference_mode():
                # Do not retain the model's full attention tensors; hooks compare layer by layer.
                model(**inputs, use_cache=False, logits_to_keep=1)
        finally:
            collector.close()
        maximum = max(x['max_abs'] for x in collector.errors.values())
        assert len(collector.errors) == 36
        print('Reference layer errors', json.dumps(collector.errors), flush=True)
        assert maximum <= 1e-5, f'Query-only float32 eager reference error {maximum}'
        reports.append(dict(images=len(images), sequence_length=len(ids), query_position=query,
                            query_decoded=processor.tokenizer.decode([int(ids[query])]),
                            grids=[m['grid'] for m in maps], max_abs=maximum,
                            per_layer_errors=collector.errors))
        print(json.dumps(reports[-1]), flush=True)
    atomic_json(OUT, dict(state='passed', dtype='bfloat16_model_float32_qk_softmax', elapsed_seconds=time.time()-start,
                          peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,
                          cases=reports))
    # Protocol gate changes only after all cases passed, and no non-attention gates are changed.
    update_protocol('quality_gates', {'query_attention_verified': True})


if __name__ == '__main__':
    main()

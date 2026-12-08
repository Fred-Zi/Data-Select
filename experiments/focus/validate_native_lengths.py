"""Check dimension-based lengths against real pixel+Swift encodings."""
import json
from pathlib import Path
from PIL import Image,ImageOps
from transformers import AutoProcessor
from native_lengths import lengths_text,token_lengths,LENGTH_CONTRACT
from runtime import atomic_json

ROOT=Path('/storage/zjs/res/selection_v2')


def main():
    processor=AutoProcessor.from_pretrained('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',local_files_only=True)
    manifest=json.loads((ROOT/'visibility/full_pool_audit_200_v4/manifest.json').read_text())
    swift={r['id']:r for r in json.loads((ROOT/'reports/training_template_audit.json').read_text())['results']}
    native={r['id']:r for r in json.loads((ROOT/'reports/diagnostic_lengths.json').read_text())['results']}
    prepared=[]
    for sample in manifest['examples']:
        sizes=[]
        if sample.get('input'):
            with Image.open(sample['input']) as image:sizes=[ImageOps.exif_transpose(image).size]
        messages=sample['prefill_messages']+[dict(role='assistant',content=sample['code'])]
        prepared.append(lengths_text(processor,messages,sizes))
    rows=token_lengths(processor,prepared);results=[]
    for sample,row in zip(manifest['examples'],rows):
        expected=swift[sample['id']];old=native[sample['id']]
        assert row['full_tokens']==expected['training_tokens'],(sample['id'],row,expected)
        assert row['prefill_tokens']==expected['prefill_tokens'],(sample['id'],'prefill differs')
        assert row['image_grid_thw']==expected['image_grid_thw'],(sample['id'],'grid differs')
        assert row['scal_causal_order_possible']==old['scal_instruction_attention_possible']
        results.append(dict(id=sample['id'],**row))
    atomic_json(ROOT/'reports/native_lengths_validation.json',dict(state='passed',total=len(rows),
        length_contract=LENGTH_CONTRACT,actual_Swift_and_image_processor_equivalence=True,results=results))
    print('Dimension-only lengths, prefill and grids match all',len(rows),'actual encodings',flush=True)


if __name__=='__main__':main()

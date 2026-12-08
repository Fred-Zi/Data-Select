"""Regression: a declared cap must bound actual grids on oversized and small inputs."""
import json
from PIL import Image
from transformers import AutoProcessor
from image_budget import configure,verify,CONTRACT,MAX_PIXELS
from runtime import atomic_json


def main():
    path='/storage/zjs/modelhub/Qwen3-VL-8B-Instruct'
    original=AutoProcessor.from_pretrained(path,local_files_only=True)
    processor=configure(AutoProcessor.from_pretrained(path,local_files_only=True))
    rows=[]
    for size in [(1600,1200),(128,128),(1280,3480)]:
        image=Image.new('RGB',size,'white')
        text=processor.apply_chat_template([dict(role='user',content=[dict(type='image',image=image),dict(type='text',text='Describe the image.')])],tokenize=False,add_generation_prompt=True)
        values=processor(text=[text],images=[image],return_tensors='pt');grids=verify(values)
        rows.append(dict(input_size=size,actual_grids=grids,actual_pixels=grids[0][1]*grids[0][2]*16**2,passed=True))
    legacy=original(text=[text],images=[image],return_tensors='pt',max_pixels=MAX_PIXELS)
    legacy_grid=legacy['image_grid_thw'].tolist()[0]
    legacy_pixels=legacy_grid[1]*legacy_grid[2]*16**2
    assert legacy_pixels>MAX_PIXELS,'Regression no longer reproduces; reevaluate installed version'
    atomic_json('/storage/zjs/res/selection_v2/reports/image_budget_validation.json',dict(state='passed',tests=rows,
        pixel_budget_contract=CONTRACT,legacy_ignored_kwarg_reproduced=True,legacy_oversized_pixels=legacy_pixels,
        actual_max_pixels=MAX_PIXELS))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()

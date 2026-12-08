"""Configure and verify the installed processor's actual pixel budget."""
MAX_PIXELS=1048576
MIN_PIXELS=65536
CONTRACT='size.shortest_edge=65536;size.longest_edge=1048576;actual_grid_verified_v1'
TRAINING_CONTRACT='qwen_vl_utils_single_resize_min64_max1024_tokens_v1'


def configure_training_environment():
    """Call before Swift loads qwen_vl_utils; avoid a second pre-resize."""
    import os
    os.environ['IMAGE_MIN_TOKEN_NUM']=str(MIN_PIXELS//32**2)
    os.environ['IMAGE_MAX_TOKEN_NUM']=str(MAX_PIXELS//32**2)


def configure(processor):
    # This Transformers version ignores a loose max_pixels kwarg. Its Qwen
    # image processor consumes SizeDict fields whose values are pixel areas.
    processor.image_processor.size=type(processor.image_processor.size)(
        shortest_edge=MIN_PIXELS,longest_edge=MAX_PIXELS)
    return processor


def verify(inputs,patch_size=16):
    grid=inputs.get('image_grid_thw')
    if grid is None:return []
    rows=grid.tolist()
    for t,h,w in rows:
        pixels=int(h)*int(w)*patch_size**2
        if int(t)!=1 or not MIN_PIXELS<=pixels<=MAX_PIXELS:
            raise ValueError(f'Actual image grid violates registered pixel budget: {(t,h,w)} ({pixels} pixels)')
    return rows

"""Run Design2Code's ViT-B/32 encoder on the two exact official CPU-preprocessed tensors."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

root = Path(__file__).resolve().parent
assets = root / 'web_assets'
sys.path.insert(0, str(assets))
from openai_clip_model import build_model

weights = assets / 'ViT-B-32.pt'
assert hashlib.sha256(weights.read_bytes()).hexdigest() == '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
archive = torch.jit.load(str(weights), map_location='cpu').eval()
model = build_model(archive.state_dict()).eval()
del archive
out_dir = root / 'web_embedding'
out_dir.mkdir(exist_ok=True)
with torch.inference_mode():
    while True:
        pending = [p for p in (root/'web_tensors').glob('*.npy') if not (out_dir/(p.stem+'.json')).exists()]
        if pending:
            model.cuda()
            for path in pending:
                start = time.time()
                pair = np.load(path, allow_pickle=False)
                assert pair.shape == (2,3,224,224) and pair.dtype == np.float32 and np.isfinite(pair).all()
                features = [model.encode_image(torch.from_numpy(img[None]).cuda()) for img in pair]
                for feature in features:
                    feature /= feature.norm(dim=-1, keepdim=True)
                similarity = (features[0] @ features[1].T).item()
                assert np.isfinite(similarity)
                if path.stem=='calibration':
                    assert abs(similarity-1)<.002
                result = dict(clip=similarity, start=start, end=time.time(),
                              input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                dest = out_dir/(path.stem+'.json')
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(result))
                tmp.replace(dest)
            del features
            model.cpu()
            torch.cuda.empty_cache()
        if len(list(out_dir.glob('*.json'))) == 485:
            break
        time.sleep(8)

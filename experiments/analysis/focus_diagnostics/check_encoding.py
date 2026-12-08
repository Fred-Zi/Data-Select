from prepare import *
import sys
sys.path.insert(0,'/storage/zjs/code/selection_v2')
from image_budget import configure_training_environment
configure_training_environment()
from native_train_data import NativeRows,EncodedRows
from swift.model import get_model_processor
from swift.template import get_template
_,sp=get_model_processor('/storage/zjs/modelhub/Qwen3-VL-8B-Instruct',model_type='qwen3_vl',load_model=False,download_model=False)
tpl=get_template(sp,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise');tpl.set_mode('train')
rows=NativeRows(BASE/'pool.json'); ids=json.loads((D/'ppl.json').read_text())
rows.ids=np.array([next(i for i,b in ids if b==m) for m in (1,2,3)])
for k,i in enumerate(rows.ids):
 e=EncodedRows(rows,tpl)[k];print(i,list(e.keys()),{n:np.shape(e[n]) for n in ['input_ids','image_grid_thw','mm_token_type_ids','pixel_values'] if n in e},flush=True)
put('cpu_encoding.json',dict(state='passed',sample_ids=rows.ids.tolist()))

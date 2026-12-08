"""CPU actual Swift encodings under frozen final-response-only protocol."""
from pathlib import Path
from copy import deepcopy
import json,time,hashlib
import numpy as np
from runtime import atomic_json,update_protocol
from image_budget import configure_training_environment,verify
R=Path('/storage/zjs');P=R/'code/selection_v2/training_protocol_20261030.json';REPORT=R/'res/selection_v2/reports/training_protocol_validation.json'

def main():
 start=time.time();config=json.loads(P.read_text());configure_training_environment()
 from swift.model import get_model_processor
 from swift.template import get_template,MaxLengthError
 from swift.dataset.utils import LazyLLMDataset
 _,processor=get_model_processor(config['base_model'],model_type='qwen3_vl',load_model=False,download_model=False)
 template=get_template(processor,max_length=32768,max_pixels=None,loss_scale='last_round',truncation_strategy='raise');template.set_mode('train')
 expected={x['id']:x for x in json.loads((R/'res/selection_v2/reports/diagnostic_lengths.json').read_text())['results']}
 samples=json.loads((R/'res/selection_v2/visibility/full_pool_audit_200_v4/manifest.json').read_text())['examples'];rows=[]
 for s in samples:
  row=dict(messages=deepcopy(s['prefill_messages'])+[dict(role='assistant',content=s['code'])],images=[s['input']] if s.get('input') else [])
  e=template.encode(row);grids=verify(e);ids=np.array(e['input_ids']);labels=np.array(e['labels']);active=np.flatnonzero(labels!=-100);x=expected[s['id']]
  assert len(ids)==x['full_tokens'],(s['id'],'length');assert grids==x['image_grid_thw'];assert len(active)>0
  assert int(active[0])==x['prefill_tokens'],(s['id'],int(active[0]),x['prefill_tokens'])
  assert np.array_equal(ids[active],labels[active]);assert np.all(labels[:x['prefill_tokens']]==-100)
  rows.append(dict(id=s['id'],tokens=len(ids),supervised_tokens=len(active),history_fully_masked=True))
  if len(rows)%25==0:atomic_json(REPORT,dict(state='validating_actual_template',completed=len(rows),total=200))
 # Verify a length violation aborts strict LazyLLMDataset rather than refetching.
 fetched=[]
 def encode(row,**kwargs):
  fetched.append(row['id'])
  if row['id']=='overlong':raise MaxLengthError('intentional boundary violation')
  return row
 lazy=LazyLLMDataset([dict(id='overlong'),dict(id='valid')],encode,strict=True)
 try:lazy[0]
 except MaxLengthError:pass
 else:raise AssertionError('strict lazy dataset silently substituted a record')
 assert fetched==['overlong'],fetched
 # Verify a real encoder raises at a deliberately too-small context length.
 small=get_template(processor,max_length=16,max_pixels=None,loss_scale='last_round',truncation_strategy='raise');small.set_mode('train')
 try:small.encode(dict(messages=[dict(role='user',content='hello '*40),dict(role='assistant',content='world '*40)]))
 except MaxLengthError:pass
 else:raise AssertionError('encoder did not reject overlong row')
 assert json.loads((R/'res/selection_v2/reports/fused_loss_equivalence.json').read_text())['state']=='passed'
 for n in [16384,32768]:assert json.loads((R/f'res/selection_v2/reports/training_pilot_{n}_fused.json').read_text())['state']=='passed'
 assert config['image_processing']['template_max_pixels'] is None
 assert config['sft']['per_device_train_batch_size']*config['sft']['world_size']*config['sft']['gradient_accumulation_steps']==16
 result=dict(state='passed',actual_examples=200,length_and_grid_mismatches=0,final_response_only=True,native_history_preserved=True,strict_overlength_aborts_without_refetch=True,actual_encoder_overlength_raise=True,fused_loss_equivalence='passed',synthetic_memory_smokes='16K and 32K passed on 48GB RTX4090',corpus_samples_trained_here=0,protocol_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),elapsed_seconds=time.time()-start,examples=rows)
 atomic_json(REPORT,result);update_protocol('quality_gates',dict(training_protocol_frozen=True));update_protocol('training',dict(protocol_file=str(P),max_length=32768,loss_scale='last_round',template_max_pixels=None))
 print(json.dumps({k:v for k,v in result.items() if k!='examples'}),flush=True)
if __name__=='__main__':main()

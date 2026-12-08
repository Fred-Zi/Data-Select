"""CPU-only, isolated import probes: never installs packages or calls paid APIs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from runtime import atomic_json

ROOT=Path('/storage/zjs');REF=ROOT/'code/selection_v2/references'
OUT=ROOT/'res/selection_v2/baseline_smoke_20261104'
def main():
    checks={
      'ScalSelect':(REF/'ScalSelect', ['scripts/feature_extract.py','--help']),
      'DataTailor':(REF/'DataTailor',['-c','import llava.model.language_model.llava_llama']),
      'Self-Filter':(REF/'Self-Filter',['-c','import self_filter.self_filter_model']),
      'COINCIDE':(REF/'COINCIDE/COINCIDE_cluster',['-c','import tinyllava.model.builder']),
      'TIVE':(REF/'TIVE_source_20261104',['compute_gradient_features.py','--help']),
      'ICONS':(REF/'ICONS',['icons/obtain_info.py','--help']),
      'InstructionGPT-4':(REF/'InstructionGPT-4',['-c',"import runpy;runpy.run_path('selector/model/models.py',run_name='probe')"]),
    }
    probes={};(OUT/'import_logs').mkdir(exist_ok=True)
    def probe(item):
        name,(cwd,argv)=item;env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',PYTHONPATH=str(cwd))
        try:
            result=subprocess.run([os.sys.executable]+argv,cwd=cwd,env=env,capture_output=True,text=True,timeout=90)
            log=result.stdout+'\n'+result.stderr
            row=dict(returncode=result.returncode,state='passed' if result.returncode==0 else 'blocked',command=[os.sys.executable]+argv,cwd=str(cwd),tail=log[-2500:])
        except Exception as exc:log=repr(exc);row=dict(state='probe_failed',error=log)
        (OUT/'import_logs'/(name+'.log')).write_text(log)
        print(json.dumps(dict(method=name,**row)),flush=True)
        return name,row
    for name,row in ThreadPoolExecutor(max_workers=2).map(probe,checks.items()):probes[name]=row
    repos={}
    for name in ['ScalSelect','DataTailor','Self-Filter','COINCIDE','ICONS','InstructionGPT-4']:
        p=REF/name
        repos[name]=dict(path=str(p),commit=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip(),
            remote=subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip(),
            status=subprocess.check_output(['git','-C',str(p),'status','--porcelain'],text=True))
    p=ROOT/'code/PRISM_Data_Selection'
    repos['PRISM']=dict(path=str(p),commit=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip(),
        remote=subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip(),
        status=subprocess.check_output(['git','-C',str(p),'status','--porcelain'],text=True))
    repos['TIVE']=json.loads((REF/'TIVE_source_20261104/provenance.json').read_text())
    versions={}
    for name in ['torch','transformers','numpy','scipy','peft','accelerate','faiss-cpu','traker','ImageReward','ms-swift']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='not_installed'
    atomic_json(OUT/'environment_inventory.json',dict(state='completed',python=platform.python_version(),versions=versions,probes=probes,repositories=repos,
        no_environment_installs=True,no_external_scoring_calls=True))

if __name__=='__main__':main()

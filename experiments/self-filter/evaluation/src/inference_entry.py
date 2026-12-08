"""Use the validated SVG engine for the remaining split, with a durable HF fallback."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
enabled=root/'gates/vllm.ready'
preparing=root/'gates/vllm.preparing'
failed=root/'logs/vllm_failure.json'
if preparing.exists() and not enabled.exists() and not failed.exists():
    deadline=time.monotonic()+180
    while not enabled.exists() and preparing.exists() and time.monotonic()<deadline:
        time.sleep(2)
if enabled.exists() and not failed.exists():
    remaining_other=any(
        len(list((root/'predictions'/b).glob('*.prediction.json')))!=n
        for b,n in {'chart600':600,'chart1800':1800,'plot':100,'web':484,'chem':128}.items())
    if not remaining_other:
        while not (root/'gates/svg.full').exists():
            time.sleep(2)
        for attempt in range(3):
            with (root/'logs/vllm_inference.log').open('a',buffering=1) as log:
                print('Launching vLLM',attempt+1,time.time(),file=log,flush=True)
                code=subprocess.call(['bash',str(root/'vllm_svg_env.sh'),str(root/'vllm_svg.py')],
                                     stdout=log,stderr=subprocess.STDOUT)
            if code==0 and (root/'generation_done.json').exists():sys.exit(0)
            failed.write_text(json.dumps(dict(time=time.time(),exit_code=code)))
            retry=root/'gates/vllm.retry'
            until=time.monotonic()+180
            while attempt<2 and not retry.exists() and time.monotonic()<until:time.sleep(2)
            if not retry.exists():break
            retry.unlink()
            failed.rename(root/'logs'/('vllm_failure.'+str(time.time_ns())+'.json'))
os.execv(sys.executable,[sys.executable,'-u',str(root/'production.py').split('/')[-1]])

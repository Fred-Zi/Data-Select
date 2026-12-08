"""Record stage, elapsed time, peak process memory, GPU utilisation and durable disk usage."""
import datetime
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from full_io import PROD
from full_status import run as report
from records import dumps

def watch():
    lock=(PROD/"state/observation.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    out=PROD/"logs/resources.jsonl"
    i=0
    while True:
        stage=PROD/"state/active-stage"
        label=stage.read_text().strip() if stage.exists() else "setup"
        gpu=subprocess.run(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True)
        jobs=[]
        for p in Path("/proc").glob("[0-9]*"):
            try:
                if (p/"cwd").resolve()!=Path.cwd():continue
                args=[os.fsdecode(x) for x in (p/"cmdline").read_bytes().split(b"\0") if x]
                roles=[Path(v).name for v in args if v.startswith("src/full_") and v.endswith(".py") and not v.endswith("watch.py")]
                if not roles:continue
                fields=dict(line.split(":",1) for line in (p/"status").read_text().splitlines() if ":" in line)
                supervisor=PROD/"state/supervisor.pid"
                external=PROD/"state/census.pid"
                if not ((supervisor.exists() and fields["PPid"].strip()==supervisor.read_text().strip())
                        or (external.exists() and p.name==external.read_text().strip())):continue
                jobs.append(dict(pid=int(p.name),role=roles[0],rss_kib=int(fields["VmRSS"].split()[0]),peak_rss_kib=int(fields["VmHWM"].split()[0])))
            except (OSError,ValueError,KeyError):
                continue
        vals=gpu.stdout.splitlines()[0].split(",") if gpu.returncode==0 and gpu.stdout.strip() else [None,None]
        with out.open("a") as f:f.write(dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),stage=label,gpu_used_mib=int(vals[0]) if vals[0] else None,gpu_pct=int(vals[1]) if vals[1] else None,data_free=shutil.disk_usage(PROD).free,system_free=shutil.disk_usage("/").free,jobs=jobs))+"\n")
        end=label=="complete" or (PROD/"state/needs-attention").exists()
        if i%10==0 or end:
            try:report()
            except Exception as exc:print(type(exc).__name__,str(exc),flush=True)
        if end:return
        i+=1
        time.sleep(60)
if __name__=="__main__":
    watch()

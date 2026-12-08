import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

label=sys.argv[1]
started=time.time()
initial=shutil.disk_usage(".").free
peak=0
child=subprocess.Popen([sys.executable,"-u",*sys.argv[2:]])
while child.poll() is None:
    try:
        used=subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],"--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True,timeout=5)
        peak=max(peak,int(used.strip()))
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    try:child.wait(timeout=3)
    except subprocess.TimeoutExpired:pass
usage=resource.getrusage(resource.RUSAGE_CHILDREN)
Path("logs",label+".resource.json").write_text(json.dumps({"exit_code":child.returncode,"start_unix":started,
        "wall_s":time.time()-started,"maxrss_kib":usage.ru_maxrss,"peak_device_used_mib_sampled_3s":peak,
        "free_disk_before":initial,"free_disk_after":shutil.disk_usage(".").free},indent=2))
sys.exit(child.returncode)

"""Original greedy layer experiment, using the user's updated resource reserve."""
from pathlib import Path
import shutil
import layer_followup_gpu as runner
from runtime import disk_reserve_gib


def disk_gate(root):
    reserve=disk_reserve_gib()
    if shutil.disk_usage(root).free<reserve*2**30:
        raise RuntimeError(f'GPU disk gate: require >={reserve:g} GiB free')


if __name__=='__main__':
    runner.disk_gate=disk_gate
    runner.main()

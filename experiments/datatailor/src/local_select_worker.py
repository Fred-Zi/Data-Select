"""Score one unclaimed frozen task at a time across the available cards."""
import collections
import fcntl
import time
from full_census import connect
from full_io import PROD,catalog
from full_selection import compute,task_for

def run():
    db=connect();es=catalog();tasks=collections.defaultdict(list)
    for sid, in db.execute("select distinct sid from feats"):
        tasks[task_for(es[sid])].append(sid)
    folder=PROD/"state/local-selection";folder.mkdir(exist_ok=True)
    order=sorted(tasks,key=lambda task:-sum(es[s]["size"] for s in tasks[task]))
    while True:
        pending=[task for task in order if not (PROD/"scores"/(task+".npz")).exists()]
        if not pending:return
        for task in pending:
            with (folder/(task+".lock")).open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                compute(db,task,tasks[task])
        time.sleep(10)
if __name__=="__main__":run()

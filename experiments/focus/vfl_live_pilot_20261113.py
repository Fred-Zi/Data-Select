"""CPU-only rolling diagnostics for the new192-output pilot; no outcome filtering."""
import time
import traceback
from vfl_size_common_20261113b import *
from vfl_size_cpu_20261113b import evaluate,evaluation_rows


def main():
    guard();last=-1;started=time.time()
    while True:
        budget()
        count=len(list((ROOT/'pilot/generations').glob('*/*.json')))
        statuses=[read(RUNS/'status'/f'901_vfl_size_r3_pilot_generate{i}.json') if (RUNS/'status'/f'901_vfl_size_r3_pilot_generate{i}.json').exists() else {} for i in range(2)]
        finished=all(s.get('state')=='succeeded' for s in statuses)
        failed=any(s.get('state') in ['failed','superseded'] for s in statuses)
        if count>0 and (count>=last+8 or finished or failed):
            for shard in range(2):evaluate('pilot',shard)
            rows=evaluation_rows('pilot');domains={}
            for task in FAMILIES:
                rr=[r for r in rows if r['task']==task]
                domains[task]=dict(evaluated=len(rr),valid=sum(r['complete_valid_output'] for r in rr),
                    truncated=sum(r['truncated'] for r in rr),invalid=sum(not r['complete_valid_output'] for r in rr))
            atomic_json(ROOT/'pilot_live_diagnostic.json',dict(state='diagnostic_only',timestamp=time.time(),generated=count,
                evaluated=len(rows),domains=domains,gate_pass_claimed=False,protocol_sha256=sha(ROOT/'protocol.json')))
            print('pilot_live',count,domains,flush=True);last=count
        if finished or failed:break
        if time.time()-started>48*3600:raise TimeoutError('Live pilot watcher48h; retain all outputs')
        time.sleep(20)


if __name__=='__main__':main()

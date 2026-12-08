import io
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
import midfocus_windowed_20261113 as window
from runtime import atomic_json


class WindowTests(unittest.TestCase):
    def exercise(self,partial=False):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['journal','chunks','scores','progress']:(root/name).mkdir()
            atomic_json(root/'protocol.json',{})
            atomic_json(root/'scheduling_protocol.json',dict(script_sha256=window.run.sha(window.__file__)))
            chunks=[dict(name=f'p0_{i}',producer=0,ids=[i*2,i*2+1]) for i in range(3)]
            atomic_json(root/'chunks.json',chunks)
            def result(sid):return dict(id=sid,state='supported',key=str(sid)),np.asarray([sid+1.])
            if partial:
                with sqlite3.connect(root/'journal/producer0.sqlite') as db:
                    db.execute('CREATE TABLE completed(id INTEGER PRIMARY KEY,report TEXT NOT NULL,target BLOB)')
                    row,target=result(0);buf=io.BytesIO();np.save(buf,target,allow_pickle=False)
                    db.execute('INSERT INTO completed VALUES(?,?,?)',(0,json.dumps(row),buf.getvalue()))
            calls=[];order=[]
            def render(sid):
                calls.append(sid);time.sleep(.2 if sid==0 else .003);return result(sid)
            def write(path,value):
                if Path(path).parent==root/'chunks' and Path(path).suffix=='.json':order.append(value['name'])
                atomic_json(path,value)
            with patch.object(window.run,'ROOT',root),patch.object(window.run,'guard'),patch.object(window.run,'reserve'),patch.object(window.run,'render_one',side_effect=render),patch.object(window.run,'score_job',side_effect=lambda name:'score_'+name),patch.object(window.run,'job') as job,patch.object(window,'atomic_json',side_effect=write),patch.object(window,'WINDOW',2):
                window.render(0,lambda:ThreadPoolExecutor(max_workers=2))
                self.assertEqual(set(calls),set(range(6))-({0} if partial else set()))
                if not partial:self.assertEqual(order[0],'p0_1')
                hashes={p.name:window.run.sha(p) for p in (root/'chunks').iterdir()}
                with patch.object(window.run,'render_one',side_effect=AssertionError('cached row recomputed')):
                    window.render(0,lambda:ThreadPoolExecutor(max_workers=2))
                self.assertEqual(hashes,{p.name:window.run.sha(p) for p in (root/'chunks').iterdir()})
                for c in chunks:
                    metadata=window.run.read(root/'chunks'/(c['name']+'.json'))
                    self.assertEqual([r['id'] for r in metadata['rows']],c['ids'])
                self.assertEqual(job.call_args.kwargs['deps'][0],'800_midfocus_r3_window0')
            with sqlite3.connect(root/'journal/producer0.sqlite') as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM completed').fetchone()[0],0)

    def test_slow_chunk_does_not_block_publishing_fast_chunks(self):self.exercise()
    def test_partial_journal_and_completed_chunks_resume_without_recompute(self):self.exercise(partial=True)

if __name__=='__main__':unittest.main()

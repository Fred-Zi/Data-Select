import datetime,time
from catalog import *
def update():
    all_sources=json.loads(P('configs/source_rows.json').read_text())
    c=sqlite3.connect('file:index/catalog.sqlite?mode=ro',uri=True,timeout=20)
    scan=json.loads(P('progress/scan.json').read_text()) if P('progress/scan.json').exists() else {}
    shards=list(c.execute('select si,pool,expected,done from shards'))
    def read(path):return json.loads(P(path).read_text()) if P(path).exists() else None
    state={'updated':datetime.datetime.now().astimezone().isoformat(),'raw_rows':{p:sum(x['source_rows'] for x in all_sources if x['pool']==p) for p in ['janus','vinci']},'policy':'Janus 须有真实图像。两池分别计数；优先真实分数，缺额才回退。合并入选 ID 训练一个 adapter。','shards_complete':sum(row[3] for row in shards),'shards_total':len(all_sources),'scan':scan}
    counts={'janus':0,'vinci':0}
    for si,p,n,done in shards:
        if done:counts[p]+=n
        elif si==scan.get('shard_id'):counts[p]+=scan['committed_rows']
    state['rows_scanned']=counts
    for name in ('selection','packed','training','verified'):
        state[name]=read(f'progress/{name}.json')
    state['stage']='全量扫描与特征提取'
    if state['shards_complete']==len(all_sources):state['stage']='全池 CUR 评分与精确选样'
    if state['selection']:state['stage']='准备合并训练数据'
    if state['packed']:state['stage']='联合 SFT 与重载验证'
    if state['verified']:state['stage']='完成'
    if P('logs/queue.log').exists():
        data=P('logs/queue.log').read_text().splitlines()
        if data:
            state['queue_event']=data[-1]
            if ' BLOCKED ' in data[-1]:state['stage']='阻塞，详见队列日志'
    atomic('progress/status.json',state);c.close()
if __name__=='__main__':
    import sys
    while True:
        update()
        if '--once' in sys.argv or P('progress/verified.json').exists():break
        time.sleep(60)

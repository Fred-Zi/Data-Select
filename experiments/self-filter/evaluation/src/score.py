from run import *
import collections,stat,subprocess,tempfile
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).parent.resolve()
PY=H/'environ/conda-envs/ms-swift-env'
def isolated(b,row,raw,svg_dst=None,recover=False,timing_path=None,web_tensor=None):
 reserve()
 with tempfile.TemporaryDirectory(dir=R/'scratch') as td:
  p=Path(td);(p/'out').mkdir();(p/'ref').mkdir();(p/'response').write_text(raw)
  if b.startswith('chart'):shutil.copy(row['reference'],p/'ref'/Path(row['reference']).name)
  if b=='web':
   shutil.copy(row['reference'],p/'ref/site.html')
   for f in ['ref','out']:shutil.copy(D2/'testset_final/rick.jpg',p/f/'rick.jpg')
  if b in ('plot','svg'):shutil.copy(row['image'],p/'input.png')
  if b=='chem':(p/'truth').write_text(row['reference'])
  env=H/'environ/conda-envs/chartmimic-eval' if b.startswith('chart') else PY
  cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv','--ro-bind','/usr','/usr','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind','/etc/fonts','/etc/fonts','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--ro-bind-try','/etc/alternatives','/etc/alternatives','--ro-bind-try','/etc/texmf','/etc/texmf','--ro-bind-try','/var/lib/texmf','/var/lib/texmf','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--bind',td,'/work','--ro-bind',str(env),str(env),'--ro-bind',str(C/'worker.py'),'/app/worker.py','--chdir','/work']
  pp=['/deps','/work','/work/chart2code']
  for src,dst in [(S/'pydeps','/deps')]+([(S/'cm/chart2code','/work/chart2code'),(S/'cm/eval_configs','/work/eval_configs')] if b.startswith('chart') else []):
   cmd+=['--ro-bind',str(src),dst]
  for fn in (['utils_latex.py','emd_utils.py'] if b=='plot' else ['svg_eval.py'] if b=='svg' else []):cmd+=['--ro-bind',str(S/fn),'/src/'+fn]
  if b=='web':
   cmd+=['--ro-bind',str(D2/'Design2Code'),'/d2/Design2Code','--ro-bind',str(C/'web_screenshot.py'),'/d2/Design2Code/metrics/screenshot_single.py','--ro-bind','/home/xzy/.cache/ms-playwright','/pw','--ro-bind','/home/xzy/.cache/clip/ViT-B-32.pt','/tmp/home/.cache/clip/ViT-B-32.pt']
  if b=='web' and recover:cmd+=['--ro-bind',str(C/'web_blocks.py'),'/app/web_blocks.py','--setenv','WEB_RECOVER','1']
  if b=='web' and recover and row['id']=='16461':
   # Measured full-page dimensions for this input. Do not raise the general limit.
   available=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
   if available>=32*2**30:cmd+=['--setenv','WEB_PIXEL_LIMIT',str(1280*225190)]
  if b=='web' and os.environ.get('WEB_COMPARE')=='1':cmd+=['--setenv','WEB_COMPARE','1']
  if os.environ.get('WEB_TRACE'):cmd+=['--setenv','WEB_TRACE','1']
  for key,val in dict(PATH=str(env/'bin')+':/usr/bin:/bin',HOME='/tmp/home',LANG='C.UTF-8',USER='worker',LOGNAME='worker',PYTHONPATH=':'.join(pp),PROJECT_PATH='/work',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/mpl',PLAYWRIGHT_BROWSERS_PATH='/pw',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='').items():cmd+=['--setenv',key,val]
  # Bound disk writes / virtual memory of generated programs. Separate user, mount and network namespaces.
  cmd+=['/usr/bin/prlimit','--fsize=268435456','--as=8796093022208' if b=='web' else '--as=25769803776','--',str(env/'bin/python'),'/app/worker.py',b]
  if timing_path or web_tensor:
   pos=cmd.index('--chdir')
   cmd[pos:pos]=['--ro-bind',str(C/'timed_worker.py'),'/app/timed_worker.py']
   cmd[-2]='/app/timed_worker.py'
  if web_tensor:
   pos=cmd.index('--chdir')
   cmd[pos:pos]=['--setenv','CAPTURE_WEB_CLIP','1']
  res=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=2100 if recover else 480)
  if b=='web' and os.environ.get('WEB_TRACE'):print(res.stdout.decode(errors='replace')[-5000:],flush=True)
  if b=='web' and (b'Images are not the same size' in res.stdout or b'Traceback (most recent call last)' in res.stdout or b'Executable doesn' in res.stdout or b'error while loading shared libraries' in res.stdout or b'BrowserType.launch:' in res.stdout or b'Generating a blank image' in res.stdout): raise RuntimeError('Browser infrastructure: '+res.stdout.decode(errors='replace')[-2500:])
  if res.returncode:raise RuntimeError(res.stdout.decode(errors='replace')[-2500:])
  def artifact(name):
   path=p/name
   if path.resolve(strict=True)!=path or not stat.S_ISREG(path.lstat().st_mode):
    raise ValueError('Expected a regular file inside this sample directory: '+name)
   return path
  v=rd(artifact('result.json'))
  if timing_path:atomic_json(timing_path,rd(artifact('stage_timing.json')))
  if web_tensor:
   staged=web_tensor.with_suffix('.tmp')
   shutil.copy(artifact('web_clip.npy'),staged);staged.replace(web_tensor)
  if svg_dst and b=='svg' and v['render']:shutil.copy(artifact('generated.png'),svg_dst)
  if svg_dst and b.startswith('chart') and v['execution']:shutil.copy(artifact('out/generated.pdf'),svg_dst)
  return v
def score(model,b,pilot=False):
 (R/'scratch').mkdir(exist_ok=True);rows=rd(manifest(b))
 if pilot:
  r=next(x for x in rows if x['id']=='117') if b=='web' else rows[0];gold=r['reference']
  if b.startswith('chart'):raw='```python\n'+Path(gold).read_text()+'\n```'
  elif b=='web':raw=Path(gold).read_text()
  elif b=='chem':raw='smiles = '+repr(gold)
  else:raw=gold
  v=isolated(b,r,raw);print(v,flush=True);assert min(float(x) for x in v.values() if type(x) in (int,float))>.98,v;return
 d=R/'predictions'/model/b;assert rd(d/'complete.json')['n']==len(rows)
 out=R/'scores'/model/b;out.mkdir(parents=True,exist_ok=True)
 def one(r):
  f=out/(r['id']+'.json');pred=d/(r['id']+'.prediction.json');sig=digest(pred)
  if f.exists():assert rd(f)['prediction_sha256']==sig;return
  detail=R/'score_errors'/model/b/(r['id']+'.json')
  was_retry=b=='web' and detail.exists()
  try:v=isolated(b,r,rd(pred)['text'],out/(r['id']+'.png') if b=='svg' else out/(r['id']+'.pdf') if b.startswith('chart') else None,recover=was_retry)
  except (subprocess.TimeoutExpired,RuntimeError) as exc:
   if '20 GiB reserve' in str(exc):raise
   atomic_json(detail,dict(id=r['id'],prediction_sha256=sig,error=str(exc)[-3000:]));
   if b=='web' and not was_retry:return one(r)
   return
  atomic_json(f,dict(id=r['id'],prediction_sha256=sig,metrics=v,**({'scorer':'design2code_stripe_retry_v1'} if was_retry else {})));detail.unlink(missing_ok=True)
 with ThreadPoolExecutor(2) as ex:
  for i,_ in enumerate(ex.map(one,rows)):
   if i%50==0:print(b,i+1,'/',len(rows),flush=True)
 if len(list(out.glob('*.json'))) != len(rows):raise RuntimeError('incomplete; consult per-example score_errors')
if __name__=='__main__':score(sys.argv[2],sys.argv[1],len(sys.argv)>3)

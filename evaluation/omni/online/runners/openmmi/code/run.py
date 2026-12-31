"""Run one OmniMMI-PA inference worker per available card."""
from replay import *
from devices import available
def run(active):
 lock=(local/'run.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 folder(500).mkdir(exist_ok=True)
 (folder(500)/'pa_v').mkdir(exist_ok=True)
 m=folder(500)/'config.json'
 if m.exists(): assert read(m)==meta
 else: save(m,meta)
 failures=Counter();done={};peaks=Counter();started=time.time()
 while True:
  for c,p in list(active.items()):
   if p.poll() is not None:
    if p.returncode:failures[c]+=1
    print('worker finished',c,p.returncode)
    del active[c]
  for f in sorted((folder(500)/'pa_v').glob('pa-*.json')):
   i=int(f.stem[3:])
   if i in done:continue
   assert 0<=i<200 and f==path(500,i)
   r=read(f);check(r,500,i)
   peaks[max(x['frames'] for x in r['trace'])]+=1
   done[i]={k:r[k] for k in ('answer','response_times_seconds')}
  summary=pa_summary(list(done.values()))
  report=dict(updated=time.strftime('%F %T'),model=str(M),results={'500':summary},peak_frames=dict(peaks),workers={c:p.pid for c,p in active.items()},failures=dict(failures))
  save(out/'progress.json',report)
  print(report['updated'],'completed',len(done),'managed workers',len(active),'failures',dict(failures))
  if len(done)==len(rows):
   assert sorted(done)==list(range(200))
   save(folder(500)/'final.json',summary);save(out/'final.json',report)
   print('COMPLETE',summary)
   return
  if sum(failures.values())>=4:raise RuntimeError('inspect worker logs before retry')
  if len(active)<min(16,len(rows)-len(done)) and (not active or any(not p.exists() for p in [local/f"500-{j}.lock" for j in range(len(rows)) if j not in done])):
   candidates=[card for card in available() if card not in active and failures[card]<2]
   if not active and not candidates:
    raise RuntimeError(f'No available OpenMMI workers. Check device selection and logs in {local}')
   for c in candidates:
    if len(active)>=len(rows)-len(done):break
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(c),HF_HOME=str(local/f'hf_{c}'),HF_MODULES_CACHE=str(local/f'cache_{c}'))
    with (local/f'{c}.log').open('a') as log:
     p=subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).with_name('replay.py')),'worker',str(c)],stdout=log,stderr=subprocess.STDOUT,env=env)
    active[c]=p
    print('started',c,p.pid);time.sleep(.26)
  time.sleep(10)
if __name__ == '__main__':
    if sys.argv[1:] == ['--smoke']:
        cards = available()
        if not cards:
            raise RuntimeError('Select an available inference device for the OpenMMI smoke test')
        card = cards[0]
        folder(500).mkdir(exist_ok=True)
        (folder(500) / 'pa_v').mkdir(exist_ok=True)
        config = folder(500) / 'config.json'
        if config.exists() and read(config) != meta:
            raise ValueError('The existing smoke result uses another configuration')
        save(config, meta)
        subprocess.run([sys.executable, '-Bu', str(Path(__file__).with_name('replay.py')),
                        'worker', str(card), '1'], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)))
        check(read(path(500, 0)), 500, 0)
        print('SMOKE_PASSED', 'openmmi', flush=True)
    else:
        children = {}
        try:
            run(children)
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

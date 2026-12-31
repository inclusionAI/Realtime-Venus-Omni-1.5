"""Grade 500 ms ViSpeak predictions with Kimi-K3 on CPU."""
import argparse
import os,sys,time,hashlib,json,fcntl,collections
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
T,A,V,Z=[P(os.environ[k]) for k in 'T A V Z'.split()]
get=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert os.environ['CUDA_VISIBLE_DEVICES']==''
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--smoke', action='store_true', help='Score only the verified ViSpeak smoke prediction')
smoke = parser.parse_args().smoke
work = T / 'judge_receipts' / ('smoke' if smoke else 'kimi_k3')
(work/'responses').mkdir(exist_ok=True,parents=True)
runlock=(work/'run.lock').open('a')
fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if smoke:
    (V/'smoke'/'SMOKE_SCORE.json').unlink(missing_ok=True)
else:
    for marker in (V/'JUDGE_ROUTES.json', Z/'full.verified', Z/'final.verified'):
        marker.unlink(missing_ok=True)
source = A.parent / 'dependencies/native_scoring'
sys.path.insert(0,str(source))
label = '__VENUS_RUN_NAME_039__2fps'
paths = {label: V/'full'/label}
helper=source/'backfill2.py'
exec(compile(helper.read_text(),str(helper),'exec'),globals())
import audit as au
assert dict(au.ann)==dict(ann)
if not smoke:
    assert get(Z/'INPUTS.json')['tasks']=={task:len(rows) for task,rows in ann.items()}
from venus_merged import merged_manifest
assert get(Z/'CHECKPOINT_VERIFIED.json') == merged_manifest(os.environ['W'])

assert meta['scorer_sha256']=='__VENUS_SHA256_104__'
assert meta['wrapper_sha256']=='__VENUS_SHA256_105__'
def cached(kind,msg):
    key=fingerprint(msg)
    if key not in receipts:
        return False
    receipt=receipts[key]
    if receipt['fingerprint'] != key or receipt['settings'] != meta:
        raise ValueError('Unexpected ViSpeak judge receipt')
    checked(kind,receipt['raw'])
    return True

from pacing import Paced,limit_info
(work/'attempts.jsonl').touch(exist_ok=True)
gate=Paced()
def current_attempts():
    for line in (work/'attempts.jsonl').read_text().splitlines():
        attempt = json.loads(line)
        if attempt.get('judge') == JUDGE:
            yield attempt
history=list(current_attempts())
if history:
    remain=max([x['time']+max(float(x.get('delay',1)),8.)-time.time() for x in history if x['status']==429]+[0])
    if remain>0:gate.wait(remain)
throttle=gate.wait
raw_fetch=fetch
def record(msg,cap,status,**kw):
    with (work/'attempts.jsonl').open('a') as out:
        fcntl.flock(out,fcntl.LOCK_EX)
        out.write(json.dumps(dict(time=time.time(),request=fingerprint(msg,cap),judge=JUDGE,status=status,**kw))+'\n')
def fetch(msg,cap):
    assert cap==MAX_TOKENS and len(msg)==1 and msg[0]['role']=='user' and isinstance(msg[0]['content'],str)
    try:r=raw_fetch(msg,cap)
    except HTTPError as e:
        info=limit_info(e) if e.code==429 else {}
        if e.code==429:
            info['gap']=gate.feedback(False,info['delay'])
        record(msg,cap,e.code,**info)
        raise
    except Exception as e:
        record(msg,cap,type(e).__name__)
        raise
    record(msg,cap,200,gap=gate.feedback(True),model=r['model'],finish=r['finish'],response_id=r['response_id'])
    return r

def score_smoke():
    from smoke_sample import prediction
    root = V / 'smoke'
    task, index, path = prediction(root, label)
    if get(V / 'CHECKPOINT_VERIFIED.json') != get(Z / 'CHECKPOINT_VERIFIED.json'):
        raise ValueError('ViSpeak smoke checkpoint mismatch')
    row = au.reconstruct(path, task, index, ann[task][index])
    row['score'] = 0
    if row['hit']:
        kind = kinds[task]
        payload = get(path)
        msg = [dict(role='user', content=build_prompt(kind, payload['prediction'] or 'null', payload))]
        request = fingerprint(msg)
        if request != row['request']:
            raise ValueError('ViSpeak smoke judge prompt mismatch')
        if not cached(kind, msg):
            response = ask(request, kind, msg)
            if response is None:
                raise RuntimeError('No valid ViSpeak judge response')
            receipts[request] = response
        row['score'] = checked(kind, receipts[request]['raw'])
    report = dict(scope='smoke', items=1, judge=meta, judged=int(row['hit']), **au.summarize([row], True))
    atomic(root / 'audited.json', [row])
    atomic(root / 'SMOKE_SCORE.json', report)
    print(root / 'SMOKE_SCORE.json', json.dumps(report, allow_nan=False))


if smoke:
    score_smoke()
    raise SystemExit(0)


seen={label:set() for label in paths}
hits=collections.Counter()
links={label:set() for label in paths}
futures={}
attempts=collections.Counter()
done=set()
queue={}
def scan(pool):
    for label,root in paths.items():
        if label in done or len(seen[label])==800:continue
        for task in ann:
            for file in sorted((root/task).glob('????.json')):
                if file in seen[label]:continue
                i=int(file.stem)
                row=get(file)
                a=ann[task][i]
                assert all(row[k]==v for k,v in a.items())
                assert (row['model'],row['index'],row['sample_id'])==(label,i,a['video'])
                normalized=au.reconstruct(file,task,i,a)
                hit=response_is_in_time(row['response_time'],a['conversations'][-1]['timespan'])
                assert hit==row['time_correct']
                if hit:
                    kind=kinds[task]
                    msg=[dict(role='user',content=build_prompt(kind,row['prediction'] or 'null',row))]
                    key=fingerprint(msg)
                    assert normalized['request']==key
                    hits[label]+=1
                    links[label].add(key)
                    if key not in futures and not cached(kind,msg):
                        queue[key]=(kind,msg)
                seen[label].add(file)
    if queue:
        allkeys=set.union(*links.values())
        assert not queue.keys() & futures.keys()
        assert set(queue) | set(futures) | allkeys.intersection(receipts) == allkeys
        log('verified requests, pending',len(allkeys),len(queue))
        for key,(kind,msg) in queue.items():
            futures[key]=(pool.submit(ask,key,kind,msg),kind,msg)
        queue.clear()
    for key,(f,kind,msg) in list(futures.items()):
        if not f.done():continue
        r=f.result()
        if r is None:
            attempts[key]+=1
            if any(x['status'] in (401,403) for x in current_attempts()) or attempts[key]>=4:raise RuntimeError('Repeated incomplete judge response '+key)
            futures[key]=(pool.submit(ask,key,kind,msg),kind,msg)
        else:
            receipts[key]=r
            del futures[key]
    for label in paths:
        if label in done or len(seen[label])!=800 or not links[label].issubset(receipts):continue
        if not (Z/'timing.verified').exists():continue
        assert get(V/'INFERENCE_COMPLETE.json')['fps2']==800
        rows=load(label)
        assert sum(map(len,rows.values()))==800
        # Rebuild aggregates from verified receipts for this run.
        finalize(label,rows)
        assert get(paths[label]/'scores_kimi_k3.json')['judged']==hits[label]
        done.add(label)
    allkeys=set.union(*links.values())
    info=dict(time=time.time(),counts={k:len(s) for k,s in seen.items()},hits=dict(hits),requests=len(allkeys),complete=len(allkeys.intersection(receipts)),pending=len(futures),done=sorted(done))
    log(info)
    atomic(Z/'judge_progress.json',info)
with ThreadPoolExecutor(max_workers=6) as pool:
    while True:
        scan(pool)
        if len(done)==len(paths):break
        time.sleep(5)
routes=dict.fromkeys(set.union(*links.values()),'primary')
atomic(V/'JUDGE_ROUTES.json',dict(judge=meta,requests=routes,counts=dict(collections.Counter(routes.values())),time=time.time()))
log('JUDGE_COMPLETE',len(routes))

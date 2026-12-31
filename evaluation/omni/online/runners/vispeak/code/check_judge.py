"""Verify the origin and completion of every ViSpeak grade without further service calls."""
import os, json, sys, hashlib, collections, time
from pathlib import Path as P
import venus_kimi as kimi
from judge_protocol import JUDGE, check_settings, fingerprint
B,A,V,Z,T=[P(os.environ[k]) for k in 'B A V Z T'.split()]
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
work=T/'judge_receipts'/'kimi_k3'
folder = V/'full'/'__VENUS_RUN_NAME_039__2fps'
attempts=[json.loads(s) for s in (work/'attempts.jsonl').read_text().splitlines() if s.endswith('}')]
attempts=[x for x in attempts if x.get('judge')==JUDGE]
successful={(x['request'],x['response_id']) for x in attempts if x['status']==200 and x['finish']=='stop' and x['model']==kimi.MODEL}
stat=collections.Counter(str(x['status']) for x in attempts)
print('judge attempts',dict(stat))
if sys.argv[1]=='partial':sys.exit()
assert sys.argv[1]=='final'
src=read(V/'JUDGE_ROUTES.json')
assert set(src['requests'].values()) <= {'primary'}
assert collections.Counter(src['requests'].values()) == src['counts']
assert read(Z/'judge_progress.json')['pending']==0
used=set()
scores = read(folder/'scores_kimi_k3.json')
assert scores['complete'] and scores['total'] == 800
config = scores['judge']
check_settings(config)
assert config == src['judge']
scripts=B/'codes/onestreamer/Eval/Proactive_Eval/ViSpeak-Bench/src'
sys.path.insert(0,str(scripts))
from vispeak.scoring import build_prompt
kinds={'Gesture_Understanding':'gu','Anomaly_Warning':'aw','Humor_Reaction':'hr','Visual_Interruption':'vi','Visual_Termination':'vt','Visual_Wake-Up':'vw'}
assert set(scores['tasks'])==set(kinds)
def expected(task):
    requests={}
    for path in (folder/task).glob('????.json'):
        row=read(path)
        if not row['time_correct']:continue
        msg=[dict(role='user',content=build_prompt(kinds[task],row['prediction'] or 'null',row))]
        requests[row['sample_id']]=fingerprint(msg)
    return requests
counts = collections.Counter()
by_task = {}
for task, stats in scores['tasks'].items():
    rows = read(folder/'judge_kimi_k3'/task/'receipts.json')
    assert len(rows) == stats['time_correct'] == stats['judge_success']
    task_counts = collections.Counter()
    keys=expected(task)
    assert rows.keys()==keys.keys()
    for sample,item in rows.items():
        key = item['fingerprint']
        used.add(key)
        route = src['requests'][key]
        assert key==keys[sample]
        origin = read(work/'responses'/(key+'.json'))
        assert origin['settings']==config and origin['route']=='primary' and origin['finish']=='stop'
        assert origin['model']==config['model'] and origin['max_tokens']==config['max_tokens']
        assert (key,origin['response_id']) in successful
        assert all(item[k] == origin[k] for k in ('model', 'raw', 'response_id', 'max_tokens', 'fingerprint'))
        task_counts[route] += 1
    counts.update(task_counts)
    by_task[task] = dict(task_counts)
assert sum(counts.values()) == scores['judged']
assert used==src['requests'].keys()
proof=dict(complete=True,endpoint=kimi.ENDPOINT,model=kimi.MODEL,temperature=kimi.TEMPERATURE,
    time=time.time(),statuses=dict(stat),attempts=len(attempts),retried_unique=sum(v>1 for v in collections.Counter(x['request'] for x in attempts).values()),
    new_validated=len(used),unique_used=len(used),by_fps={'2':dict(counts)},by_task={'2':by_task},
    attempts_sha256=sha(work/'attempts.jsonl'),code={f.name:sha(f) for f in [A/'judge.py',A/'judge.sh',A/'judge_protocol.py',A/'venus_kimi.py',A/'check_judge.py',A/'pacing.py',A.parent/'dependencies/native_scoring/api_next.py',A.parent/'dependencies/native_scoring/backfill2.py']})
tmp=Z/'judge_audit.tmp'
tmp.write_text(json.dumps(proof,indent=2)+'\n')
tmp.replace(Z/'judge_audit.json')
print('validated ViSpeak at 2 FPS',dict(counts),'unique requests',len(used))

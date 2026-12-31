"""Offline verification of 500 ms timing, model replies, time gates and official judge scores."""
from pathlib import Path as P
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv,os,sys,time,hashlib,json,math,statistics
B,T,V,Z,W=[P(os.environ[k]) for k in 'B T V Z W'.split()]
from venus_stream import system_prompt
from judge_protocol import JUDGE, check_settings, fingerprint
E=B/'codes/onestreamer/Eval'
VIS=E/'Proactive_Eval/ViSpeak-Bench'
sys.path.insert(0,str(VIS/'src'))
from vispeak.prompts import ACTIVE_TASKS,build_online_task_prompt
from vispeak.scoring import response_is_in_time,build_prompt,parse_json_response,score_payload
kinds={'Gesture_Understanding':'gu','Anomaly_Warning':'aw','Humor_Reaction':'hr','Visual_Interruption':'vi','Visual_Termination':'vt','Visual_Wake-Up':'vw'}
def get(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def fp(d):return hashlib.sha256(json.dumps(d,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(f,d):
    u=f.with_suffix('.tmp')
    u.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    u.replace(f)
FOLDER = V/'full'/'__VENUS_RUN_NAME_039__2fps'
tok=get(W/'added_tokens.json')
turn,inter,end=map(tok.get,('<|turn_eos|>','<|interrupt|>','</unit>'))
assert turn and inter and end
ann={t:get(VIS/'data/annotations'/(t+'.json')) for t in ACTIVE_TASKS}
assert set(ann)==set(kinds)
for task, items in ann.items():
    copy = B / 'sources/vispeak/annotations' / (task + '.json')
    if copy.exists() and get(copy) != items:
        raise ValueError(f'Media annotations do not match ViSpeak for {task}')
assert sum(map(len,ann.values()))==800 and len({a['video'] for aa in ann.values() for a in aa})==700
prompt = system_prompt()
def reconstruct(file,task,i,a):
    r=get(file)
    assert (r['sample_id'],r['index'],r['model'])==(a['video'],i,file.parent.parent.name)
    assert all(r[x]==v for x,v in a.items())
    assert r['task_prompt']==build_online_task_prompt(task,a)
    assert r['system_prompt']==prompt
    assert r['evaluation_mode']=='online_proactive'
    ref=a['conversations'][-1]['timespan']
    start=a.get('video_start_time',0)
    h=r['dialog_history'];op=vis=None;interrupt=False
    for j,z in enumerate(h):
        assert z['unit']==j and z['time']==start+(j+1)/2 and z['user_injected']==(j==0)
        assert z['time']<=ref[1]+2+1e-7 and z['ids'][-1]==end
        if inter in z['ids']:interrupt=True
        if z['speak']:
            if op is None:op=z['time']
            if z['text'].strip() and vis is None:vis=z['time']
        if turn in z['ids'] or not z['speak']:
            if vis is not None:assert j==len(h)-1
            else:op=None
    pred=r['prediction']
    assert (vis is not None)==bool(pred)
    t=op if pred else None
    assert r['response_time']==t and vis==r['first_visible_time']
    hit=response_is_in_time(t,ref)
    assert hit==r['time_correct']
    early=t is not None and t<ref[0]
    late=t is not None and t>ref[1]+2.
    assert int(hit)+int(early)+int(late)+int(not pred)==1
    msg=[dict(role='user',content=build_prompt(kinds[task],pred or 'null',a))] if hit else []
    return dict(idx=i,task=task,sample=fp(a['video']),onset=t,visible=vis,hit=hit,early=early,late=late,silent=not pred,
                different=t!=vis,interrupt=interrupt,stop=pred=='Stop',steps=len(h),hit_stop=hit and pred=='Stop',
                open_end=bool(pred and h[-1]['speak'] and turn not in h[-1]['ids']),
                text_hash=fp(pred),ref=ref,request=fingerprint(msg) if hit else None,file_sha=sha(file))
def audit_row(item):
    task, index, annotation = item
    path = FOLDER / task / f'{index:04d}.json'
    return reconstruct(path, task, index, annotation)


def summarize(rows,scored):
    fields=['hit','early','late','silent','different','interrupt','stop','hit_stop','open_end','steps']
    tasks={}
    for task in kinds:
        x=[r for r in rows if r['task']==task]
        if not x:continue
        c={key:sum(r[key] for r in x) for key in fields}
        if scored:
            c['score']=sum(r['score'] for r in x)/len(x)
            c['conditional']=sum(r['score'] for r in x)/c['hit'] if c['hit'] else 0
        tasks[task]=dict(n=len(x),time=c['hit']/len(x),**c)
    agg={key:sum(r[key] for r in rows) for key in fields}
    if tasks:
        for key in (['time','score','conditional'] if scored else ['time']):agg[key]=statistics.mean(v[key] for v in tasks.values())
    return dict(n=len(rows),tasks=tasks,macro=agg)
def validate_scores(rows,d):
    report=get(d/'scores_kimi_k3.json')
    assert report==get(d/'scores.json') and report['complete'] and report['total']==len(rows)==800
    conf=report['judge']
    assert conf['scorer_sha256']==sha(VIS/'src/vispeak/scoring.py') and conf['wrapper_sha256']==sha(E/'run_script/score.py')
    check_settings(conf)
    for task,kind in kinds.items():
        j=d/'judge_kimi_k3'/task
        recs,judged=get(j/'receipts.json'),get(j/'judged.json')
        x=report['tasks'][task]
        assert x['complete'] and x['judge_pending_or_failed']==0 and x['total']==x['recorded']==len(ann[task])==len(judged)
        assert len(recs)==x['time_correct']==x['judge_success']
        points=0
        for v in rows:
            if v['task']!=task:continue
            key=ann[task][v['idx']]['video']
            j=judged[key]
            assert v['onset']==j['response_time'] and v['ref']==j['reference_time'] and v['hit']==j['time_correct']==(key in recs)
            v['score']=j['score']
            if v['hit']:
                r=recs[key]
                assert r['request_id']==key and r['status']==j['judge_status']=='ok'
                assert r['model']==JUDGE['model'] and r['max_tokens']==JUDGE['max_tokens'] and r['response_id']
                assert r['fingerprint']==v['request']
                assert 0<=v['score']<=5 and score_payload(kind,parse_json_response(r['raw']))==r['parsed']==v['score']
                v['receipt']=r['fingerprint']
            else:assert v['score']==0
            points+=v['score']
        assert points==x['answer_score']
    agg=summarize(rows,True)['macro']
    assert agg['hit']==report['judged']
    for a,b in [('time','time_accuracy'),('score','answer_average_score_overall'),('conditional','answer_average_score_time_correct')]:
        assert math.isclose(agg[a],report['task_macro'][b],abs_tol=1e-12)
    return sha(d/'scores_kimi_k3.json')
if __name__ == '__main__':
    mode = sys.argv[1]
    assert mode in ('timing', 'final')
    assert get(V/'INFERENCE_COMPLETE.json')['fps2'] == 800
    allrows = [(task, i, a) for task in kinds for i, a in enumerate(ann[task])]
    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(audit_row, allrows))
    assert len(rows) == 800
    for task in kinds:
        assert len(list((FOLDER/task).glob('????.json'))) == len(ann[task])

    out = dict(mode=mode, time=time.time(), results={}, scores_sha256={})
    if mode == 'final':
        out['scores_sha256']['fps2'] = validate_scores(rows, FOLDER)
        used = {}
        for row in rows:
            if row['hit']:
                assert used.setdefault(row['receipt'], row['score']) == row['score']
        routes = get(V/'JUDGE_ROUTES.json')
        assert routes['judge'] == get(FOLDER/'scores_kimi_k3.json')['judge']
        assert routes['requests'] == dict.fromkeys(used,'primary')
        assert Counter(routes['requests'].values()) == routes['counts']
        out['judge'] = routes['judge']
        out['routes'] = routes['counts']
    out['results']['fps2'] = summarize(rows, mode == 'final')
    save(T/f'rows_{mode}.json', {'fps2': rows})
    save(Z/f'audit_{mode}.json', out)

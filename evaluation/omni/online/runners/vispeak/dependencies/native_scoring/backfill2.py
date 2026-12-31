from api_next import *
import score as official
kinds=dict(Gesture_Understanding='gu',Anomaly_Warning='aw',Humor_Reaction='hr',Visual_Interruption='vi',Visual_Termination='vt',**{'Visual_Wake-Up':'vw'})
ann={k:json.loads((VIS/'data/annotations'/(k+'.json')).read_bytes()) for k in ACTIVE_TASKS}
assert sum(map(len,ann.values()))==800
meta=dict(**JUDGE,scorer_sha256=hashlib.sha256((VIS/'src/vispeak/scoring.py').read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest(),gate='OneStreamer response_is_in_time; miss=0')
receipts={}
for path in (work/'responses').glob('*.json'):
    receipt=json.loads(path.read_bytes())
    if (receipt.get('settings')==meta and receipt.get('finish')=='stop'
            and receipt.get('fingerprint')==path.stem and receipt.get('model')==kimi.MODEL
            and receipt.get('max_tokens')==MAX_TOKENS and receipt.get('response_id')
            and receipt.get('route')=='primary'):
        receipts[path.stem]=receipt
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
def load(label):
    path=paths[label]; data={}
    for task,refs in ann.items():
        rr=[]
        for f in sorted((path/task).glob('????.json')):
            i=int(f.stem);r=json.loads(f.read_bytes());a=refs[i];gt=a['conversations'][-1]
            assert all(r[x]==a[x] for x in ('video','conversations'))
            if 'gesture' in a:assert a['gesture']==r['gesture']
            assert (r['sample_id'],r['index'],r['model'])==(a['video'],i,path.name)
            assert response_is_in_time(r['response_time'],gt.get('timespan',gt.get('time')))==r['time_correct']
            rr.append(r)
        assert len(set(r['sample_id'] for r in rr))==len(rr)
        data[task]=rr
    return data
def job(path,task):return dict(bench='vispeak',task=task,judge_directory=path/'judge_kimi_k3'/task)
def ask(fp,kind,msg):
    # Missing credentials are a configuration error, not a transient API failure.
    kimi.api_key()
    for attempt in range(5):
        try:
            throttle()
            result=fetch(msg,MAX_TOKENS)
            if result['fingerprint'] != fp or result['finish'] != 'stop':
                raise ValueError('ViSpeak judge response does not match the request')
            result.update(max_tokens=MAX_TOKENS,settings=meta,route='primary')
            checked(kind,result['raw'])
            atomic(work/'responses'/(result['fingerprint']+'.json'),result)
            return result
        except Exception as e:
            code=getattr(e,'code',0)
            log('retry',fp[:10],type(e).__name__,code,attempt+1)
            if code==429:throttle(8)
            if code in (401,403):break
            if attempt<4:time.sleep((2**attempt)*(5 if code==429 else 1)+random.random())
    return None
def finalize(label,data):
    out=paths[label];summaries={}
    for task,rows in data.items():
        if len(rows)!=len(ann[task]):return
        def replay(requests,parse,cap,directory,config,dry_run):
            verdicts={}
            for sample,msg in requests:
                fp=fingerprint(msg);r=receipts[fp]
                pts=checked(kinds[task],r['raw'])
                assert r['fingerprint']==fingerprint(msg,r['max_tokens']) and parse(r['raw'])==pts
                verdicts[sample]=dict(request_id=sample,fingerprint=r['fingerprint'],max_tokens=r['max_tokens'],status='ok',parsed=pts,**{k:r[k] for k in ('raw','model','response_id','time')})
            atomic(directory/'receipts.json',verdicts)
            return verdicts
        official.evaluate_requests=replay
        summaries[task]=official.score(job(out,task),rows,{},False)
        assert summaries[task]['complete'] and summaries[task]['recorded']==len(rows)
    keys=('time_accuracy','answer_average_score_overall','answer_average_score_time_correct')
    macro={k:sum(x[k] for x in summaries.values())/6 for k in keys}
    report=dict(run=label,judge=meta,tasks=summaries,task_macro=macro,total=800,judged=sum(x['judge_success'] for x in summaries.values()),complete=True)
    atomic(out/'scores_kimi_k3.json',report)
    atomic(out/'scores.json',report)
    log('complete',label,report['judged'],macro)

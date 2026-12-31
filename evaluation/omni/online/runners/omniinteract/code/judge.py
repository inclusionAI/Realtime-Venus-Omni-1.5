"""Score current Realtime-Venus-Omni-1.5 outputs with Kimi-K3 and a per-run receipt cache."""
import os,sys,fcntl,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
D,L,F,X=[Path(os.environ[name]) for name in 'D L F X'.split()]
from scoring_inputs import inference_dir, scoring_rows

sys.path.insert(0, str(F.parent / 'dependencies/native_audio_v2'))
import run_eval as api
from run_eval import k,read,save,sha
from llm_judge import JudgeAPICallError
rows = scoring_rows(inference_dir(D))
MODE = 'aligned'
cache=D/'judge_receipts'


def plan(r):
    sid=r['sample_id']
    where=D/'bounded'/MODE
    item=read(where/sid/'item.json')
    assert item['sample_id']==sid and item['mode']==MODE and item['gt_sha256']==r['gt_sha256']==sha(item['gt_json'])
    assert item['slots']==r['slots'] and item['scene_type']==r['scene']
    opts=SimpleNamespace(input_mode=MODE,timing_dir=where)
    _,_,raw=api.validated_input(item,opts)
    slots=[q.to_dict() for q in api.build_slots(read(item['gt_json']),item['scene_type'],60.)]
    assert len(slots)==r['slots']
    mat=api.build_word_matching(slots,api.normalize_chunks({'chunks':raw}))
    pj=k.PlanJudge()
    assert api.score(mat,pj)['status']=='ok'
    assert all(k.request_hash(k.request_payload(s,u))==key and s in k.SCHEMAS and isinstance(u,str)
               for key,(s,u) in pj.requests.items())
    return item,pj.requests

def validate(key, system):
    receipt = read(cache / (key + '.json'))
    if not k.valid_response(receipt, system, key):
        raise ValueError(f'Invalid OmniInteract verdict {key}')


def main():
    assert sys.argv[1:]==['--online-this-run'] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    todo={r['sample_id']:r for r in rows}
    if len(todo) != len(rows):
        raise ValueError('Duplicate OmniInteract sample IDs')
    missing = [sid for sid in todo if not (D / 'bounded' / MODE / sid / 'item.json').is_file()]
    if missing:
        raise ValueError(f'Missing validated speech observations for {len(missing)} cases')
    reqs={};planned={};pending={};hist=Counter();failed=set();video_count=Counter()
    with k.HttpxKimiTransport(8,1.35) as transport, ThreadPoolExecutor(8) as pool:
        judge=k.KimiScorer(transport,cache)
        def call(key,s,u):
            for n in range(4):
                try:
                    judge._generate(s,u)
                    return True
                except (JudgeAPICallError,FileNotFoundError) as err:
                    print('RETRY',key[:15],n,type(err).__name__,flush=True)
                    time.sleep(4*(n+1))
            return False
        while todo or pending:
            for key,future in list(pending.items()):
                if not future.done():continue
                if not future.result():failed.add(key)
                del pending[key]
            ready = sorted(todo)
            for sid in ready:
                item,requests=plan(todo[sid])
                planned[sid]=item
                for key,(s,u) in requests.items():
                    hist[MODE]+=1
                    if key in reqs:
                        assert reqs[key]==(s,u)
                        continue
                    reqs[key]=(s,u)
                    if (cache/(key+'.json')).exists():
                        validate(key, s)
                    else:pending[key]=pool.submit(call,key,s,u)
                video_count[MODE]+=1
                del todo[sid]
            state=dict(at=time.time(),judge=k.CONFIG,videos=dict(video_count),planned_calls=dict(hist),unique=len(reqs),
                       pending=len(pending),failed=len(failed),requested=judge.stats['api_call'])
            save(X/'judge_progress.json',state)
            if ready:print(time.strftime('%T'),state,flush=True)
            if todo or pending:time.sleep(7)
    if planned.keys() != {r['sample_id'] for r in rows}:
        raise ValueError('Incomplete OmniInteract alignment coverage')
    if failed:save(L/'retry.json',sorted(failed));raise RuntimeError('Missing receipts. Resume the same queue.')
    save(D/f'{MODE}_manifest.json',dict(items=[planned[r['sample_id']] for r in rows]))
    save(D/'PLAN.json',dict(**state,keys=list(reqs)))
    for key, (system, _) in reqs.items():
        validate(key, system)
    save(L/'judge.done',state)

if __name__=='__main__':
    with (X/'grading.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

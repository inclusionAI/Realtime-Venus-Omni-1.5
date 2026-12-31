from pathlib import Path
from datetime import datetime
import argparse
import json,os,runpy,time

parser = argparse.ArgumentParser(description='Grade Memory InteractionBench predictions')
parser.add_argument('folder', type=Path)
parser.add_argument('--smoke', action='store_true', help='Score only the completed smoke run')
args = parser.parse_args()
folder = args.folder
reference=Path(__file__).resolve().parent / 'runner/scoring/score_ready.py'
os.umask(0o077)
def read(p):return json.JSONDecoder().raw_decode(p.read_text().lstrip())[0]
def select(pattern):
 return {r['item_id']:r for f in sorted(folder.glob(pattern))
         if f.name not in ('PROGRESS.json','COMPLETE.json')
         for r in [read(f)] if r.get('complete') is True}
os.environ['CUDA_VISIBLE_DEVICES'] = ''
official=runpy.run_path(str(reference))
if args.smoke:
    from interaction_smoke import score_smoke
    from run import CATALOG, MODEL, ROLE
    score_smoke(official, folder, folder / 'smoke_subset', CATALOG, MODEL, ROLE, memory=True)
    raise SystemExit(0)

full=select('shard_*/*.json')
smoke=select('smoke/*.json')
print('SNAPSHOT',datetime.now().astimezone().isoformat(timespec='seconds'),'FULL',len(full),'SMOKE',len(smoke),flush=True)
run=folder/'partial_reports'/'live_follow_kimi'
run.mkdir(parents=True,exist_ok=True)
_,items,evaluation,judgebase,judgeapi=official['sources']()
def publish():
    judged=evaluation.aggregate(list(valid.values()))['overall']
    write(run/'progress.json',{'inferred':len(full),'judged':len(valid),
        'all_judged':{k:judged.get(k) for k in fields}})


judge=official['make_judge'](judgeapi,judgebase,run)
fields=('n_items','total_score','accuracy','timing_accuracy','silence_compliance')
out=run/'work'
out.mkdir(exist_ok=True)
verdicts=run/(official['JUDGE_SCOPE']+'_verdicts')
verdicts.mkdir(exist_ok=True)
valid={read(f)['item_id']:read(f) for f in verdicts.glob('*.json')}
retry_at={}
def write(path,data):
 temp=path.with_suffix('.tmp')
 temp.write_text(json.dumps(data,ensure_ascii=False)+'\n')
 temp.replace(path)
def score(i,pred):
 (out/'items.txt').write_text(i+'\n')
 (out/'preds.jsonl').write_text(json.dumps(pred,ensure_ascii=False)+'\n')
 cfg=evaluation.EvalConfig(predictions=str(out/'preds.jsonl'),data=str(official['DATA']),
    mcq_key=str(official['DATA']/'mcq/mcq_key_v4.jsonl'),items=str(out/'items.txt'),skip_missing=False,
    judge=judge.name,judge_cache=str(judge.cache_path),judge_prompt='v2',delta=5.,pre_tol=1.,use_gate=False)
 summary,new=evaluation.evaluate(cfg,judge=judge)
 if len(new)!=1 or new[0]['item_id']!=i: raise RuntimeError('Unexpected judge result')
 return new[0]
for _ in range(2880):
 full=select('shard_*/*.json')
 waiting=[i for i in full if i not in valid and retry_at.get(i,0)<time.monotonic()]
 for i in waiting:
  try:
   result=score(i,full[i])
   write(verdicts/(str(len(valid))+'.json'),result)
   valid[i]=result
   print('SCORED',len(valid),len(full),flush=True)
  except official['JudgeRequestRejected']:
   raise
  except Exception as e:
   print('RETRY',type(e).__name__,i,flush=True)
   retry_at[i]=time.monotonic()+60
 if valid:
  publish()
 complete=(folder/'INFERENCE_COMPLETE.json').exists()
 partial=(folder/'INFERENCE_PARTIAL.json').exists()
 if complete and partial:
  raise RuntimeError('Conflicting inference markers. Use a fresh output directory.')
 expected=None
 if complete or partial:
  marker=folder/('INFERENCE_COMPLETE.json' if complete else 'INFERENCE_PARTIAL.json')
  expected=read(marker)['items']
  if complete and expected!=len(items):
   raise RuntimeError('Inference completion must cover the full benchmark')
 if expected is not None and len(full)==expected and valid.keys()==full.keys():
  if complete and full.keys()!=items.keys():
   raise RuntimeError('Inference IDs must match the full benchmark')
  (folder/('SCORE_PARTIAL.json' if complete else 'SCORE_COMPLETE.json')).unlink(missing_ok=True)
  records=[valid[i] for i in sorted(valid)]
  if partial and not records:
   write(folder/'SCORE_PARTIAL.json', {'n_items': 0})
   raise SystemExit('No completed InteractionBench predictions to score')
  summary=evaluation.aggregate(records)
  evaluation.write_outputs(folder/'scores',summary,records)
  write(folder/('SCORE_COMPLETE.json' if complete else 'SCORE_PARTIAL.json'),summary['overall'])
  status = 'FULL_DATASET_SCORED' if complete else 'PARTIAL_DATASET_SCORED'
  print(status, len(records), '/', len(items), flush=True)
  if partial:
   raise SystemExit(1)
  break
 time.sleep(15)
else:
 raise TimeoutError('Memory InteractionBench scoring did not finish within the polling limit')

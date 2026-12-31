#!/usr/bin/env python3
"""Prepare and score Native Audio v2. Offline by default. Public reference code stays unmodified."""
from __future__ import annotations
import argparse, json, re, sys, wave
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'code'))
sys.path.insert(0,str(HERE/'evaluator'))
from common import normalize_chunks
from build_slots import build_slots
from match_slots import build_matching
from native_score import compute_unified_eval, _has_hard_spill
from word_slots import VERSION,build_word_matching
from word_timing import support,check
from prepare import read,save,sha
from summarize_unified_eval import build_summary
import kimi_judge as k

def score(mat,judge):
    return compute_unified_eval(mat,judge,w_ack=.2,decay_alpha=1.,decay_gamma=1.,
        core_quality_threshold=.5,count_unmatched_as_fp=True,evaluate_interrupted_outputs=True,partial_quality_threshold=.5)

def manifest(path):
    raw=path.read_text(encoding='utf-8')
    try:data=json.loads(raw)
    except json.JSONDecodeError:data=[json.loads(l) for l in raw.splitlines() if l.strip()]
    rows=(data.get('items',[data]) if isinstance(data,dict) else data)
    if not rows:raise ValueError('Empty manifest')
    names=set()
    for row in rows:
        for key in ('model_json','gt_json','playout_json','wav'):
            if row.get(key):row[key]=str((path.parent/row[key]).resolve())
        sid=row['sample_id']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',sid) or sid in {'.','..'} or sid in names:
            raise ValueError('Duplicate or unsafe sample id: '+sid)
        names.add(sid)
    return rows

def validated_input(row, opts):
    if row.get("mode") != "aligned" or opts.input_mode != "aligned":
        raise ValueError("OmniInteract scoring requires the aligned Talker transcript")
    src = Path(row["model_json"])
    play = Path(row["playout_json"])
    wave_file = Path(row["wav"])
    dest = opts.timing_dir / row["sample_id"]
    audit = read(dest / "timing.json")
    binding = audit["binding"]
    if not (row["transcript_sha256"] == binding["input"] == sha(src)
            and binding["playout"] == sha(play)
            and sha(dest / "words.json") == audit["output_sha256"]):
        raise ValueError("Prepared transcript does not match the current input")
    if not row["audio_sha256"] == binding["wav"] == sha(wave_file):
        raise ValueError("Prepared WAV identity mismatch")
    hz, spans = support(read(play))
    with wave.open(str(wave_file), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (hz, 2, 1):
            raise ValueError("Expected mono int16 PCM")
        if max((i[-1][1] for i in spans.values()), default=0) > f.getnframes():
            raise ValueError("PCM spans exceed file")
    raw = read(src)
    fixed = read(dest / "words.json")
    for ch in fixed['chunks']:check(ch,(hz,spans))
    # Empty envelopes still count for physical spill, never for response text.
    keep=iter(fixed['chunks']); as_input=[]
    for i,entry in enumerate(audit['chunks']):
        t=raw['chunks'][i]
        if entry['stats']['kept']:
            ch=next(keep)
            if ch['timestamp']!=t['timestamp']:raise ValueError('Timing repair moved an utterance')
            as_input.append(ch)
        else:as_input.append(dict(text='',timestamp=t['timestamp'],aligned_words=[]))
    if next(keep,None) is not None or len(as_input)!=len(raw['chunks']):raise ValueError('Missing envelopes')
    return fixed,audit,as_input

def run(opts):
    rows=manifest(opts.manifest)
    out=opts.out_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(version=VERSION,judge=k.CONFIG,judge_code=sha(k.kimi.__file__),manifest=sha(opts.manifest),mode=opts.input_mode,
        code={str(f.relative_to(HERE)):sha(f) for f in sorted([HERE/p for p in
        ('run_eval.py','prepare.py','word_timing.py','word_slots.py','native_score.py')]+list((HERE/'evaluator').glob('*.py')))},
        prepared=str(opts.timing_dir),device='cpu')
    if (out/'protocol.json').exists():
        if read(out/'protocol.json')!=fingerprint:raise ValueError('Output bound to another run')
    elif any(out.iterdir()):raise ValueError('Choose a new directory for v2')
    save(out/'protocol.json',fingerprint)
    all_keys={};jobs=[];stats=Counter()
    for r in rows:
        sid=r['sample_id'];gt=Path(r['gt_json'])
        if r.get('gt_sha256') and r['gt_sha256']!=sha(gt):raise ValueError('Changed annotations')
        slots=[s.to_dict() for s in build_slots(read(gt),r['scene_type'],60.)]
        fixed,audit,raw=validated_input(r,opts)
        dest=out/'timing'/sid
        save(dest/'words.json',fixed)
        audit['output_sha256']=sha(dest/'words.json')
        save(dest/'timing.json',audit)
        mat=build_word_matching(slots,normalize_chunks({'chunks':raw}))
        old=build_matching(slots,normalize_chunks(read(r['model_json'])))
        for before,after in zip(old['slots'],mat['slots']):
            if _has_hard_spill(before,before['all_chunks'])!=_has_hard_spill(after,after['all_chunks']):
                raise ValueError('Physical spill changed')
        if len(old['unmatched_chunks'])!=len(mat['unmatched_chunks']):raise ValueError('Unmatched penalty changed')
        mat['meta']=dict(sample_id=sid,gt_json=str(gt),model_json=str(dest/'words.json'),scene_type=r['scene_type'],matching=VERSION)
        plan=k.PlanJudge();score(mat,plan);all_keys.update(plan.requests)
        fp=out/(sid+'.unified_match.json')
        save(fp,mat)
        jobs.append((r,fp));stats.update(audit['stats'])
    cache=out/'receipts'
    missing=[]
    for key,(system,user) in all_keys.items():
        for base in [cache,*opts.seed_cache]:
            seed=base/(key+'.json')
            if not seed.exists():continue
            rec=read(seed)
            if not k.valid_response(rec,system,key):raise ValueError('Invalid judge receipt')
            if seed.parent!=cache:save(cache/seed.name,rec)
            break
        else:missing.append(key)
    info=dict(samples=len(rows),timing=dict(stats),requests=len(all_keys),missing=len(missing))
    save(out/'plan.json',info);print(json.dumps(info))
    if opts.match_only:return
    if missing and not opts.online:
        raise RuntimeError('Missing verdicts. Offline only: use --match-only for matching, or supply a verified cache.')
    if missing:
        with k.HttpxKimiTransport(1,1.35) as transport:
            model=k.KimiScorer(transport,cache)
            for key in missing:model._generate(*all_keys[key])
    model=k.KimiScorer(k.Offline(),cache)
    records=[]
    for r,match_file in jobs:
        mat=read(match_file);metric=score(mat,model)
        if metric['status']!='ok':raise ValueError('Incomplete score')
        path=out/(r['sample_id']+'.unified_eval.json')
        metric['meta']=dict(mat['meta'],match_json=str(match_file),judge_api_model=k.CONFIG['model'],judge=k.CONFIG)
        save(path,metric)
        records.append(dict(mat['meta'],metric_json=str(path),match_json=str(match_file),status='ok'))
    save(out/'items.json',dict(items=records))
    summary=build_summary(out,out/'items.json')
    if summary['summary']['success']!=len(rows):raise ValueError('Incomplete coverage')
    summary['judge']=k.CONFIG
    save(out/'unified_eval_summary.json',summary)
    print('All Global',summary['summary']['paper_metrics']['exp_f1']['all_global']['IA_QTF1'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--out-dir','--out_dir',required=True,type=Path)
    p.add_argument('--input-mode', choices=('aligned',), default='aligned')
    p.add_argument('--timing-dir', required=True, type=Path, help='Verified playback timing for aligned transcripts')
    p.add_argument('--seed-cache',action='append',default=[],type=Path)
    p.add_argument('--match-only',action='store_true')
    p.add_argument('--online',action='store_true',help='Request missing Kimi K3 verdicts using MOONSHOT_API_KEY')
    run(p.parse_args())

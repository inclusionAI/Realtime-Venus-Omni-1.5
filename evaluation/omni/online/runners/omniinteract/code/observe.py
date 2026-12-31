"""Validate Talker playback and align its transcript on the CPU."""
from pathlib import Path
import sys,os,fcntl
import time
import audio as au
from audio import torch,Qwen3ForcedAligner,read,save,digest
from prepare import bounded,sha
from word_timing import support,check
from scoring_inputs import scoring_rows
D,L,P,X,F=[Path(os.environ[k]) for k in 'D L P X F'.split()]
mode=sys.argv[1]; part,total=map(int,sys.argv[2:4])
if mode != 'aligned' or not 0 <= part < total:
    raise ValueError('Expected aligned and a valid worker index')
device = 'cpu'


def run_one(r, aligner):
    sid=r['sample_id'];n=r['output_name']
    src=au.RUN/'inference'/n
    out=D/'audio'/au.RUN.name/n
    local=D/'bounded'/mode/sid
    if (local/'item.json').exists():return
    au.run_one(r,aligner)
    receipt=read(out/(mode+'.done'))
    assert receipt['wav']==read(src/'.done')['wav_sha256']
    transcript=out/receipt['file'];playout=src/'playout.json';wav=src/'output.wav'
    data_root = Path(read(au.RUN / 'protocol.json')['data_root'])
    gt = (data_root / r['annotation']).resolve(strict=True)
    if not gt.is_relative_to(data_root):
        raise ValueError('Annotation lies outside the configured OmniInteract data root')
    assert digest(gt)==r['gt_sha256'] and digest(transcript)==receipt['sha']
    play=read(playout);clock=support(play)
    raw=read(transcript)
    fixed,audit=bounded(raw,play)
    for chunk in fixed['chunks']:check(chunk,clock)
    audit['binding']=dict(wav=receipt['wav'],input=receipt['sha'],playout=sha(playout),
                           window_alignment=False,device=device,code={n:sha(F.parent/'dependencies/native_audio_v2'/n) for n in ('prepare.py','word_timing.py')})
    save(local/'words.json',fixed)
    audit['output_sha256']=sha(local/'words.json')
    save(local/'timing.json',audit)
    item=dict(sample_id=sid,scene_type=r['scene'],gt_json=str(gt),model_json=str(transcript),
              gt_sha256=r['gt_sha256'],slots=r['slots'],audio_sha256=receipt['wav'],
              transcript_sha256=receipt['sha'],mode=mode,playout_json=str(playout),wav=str(wav))
    save(local/'item.json',item)
    print('READY',mode,sid,audit['stats'],flush=True)

def worker():
    torch.manual_seed(0)
    rows = scoring_rows(au.RUN)
    aligner = Qwen3ForcedAligner.from_pretrained(
        str(P / 'align'), dtype=torch.float32, device_map=device, local_files_only=True)
    print('MODEL_READY',mode,part,device,flush=True)
    todo=sorted(rows,key=lambda r:r['approx_duration'])[part::total]
    for row in todo:
        if not au.ready(row):
            raise FileNotFoundError(f"Missing inference for {row['output_name']}. Run inference first.")
        run_one(row, aligner)
    save(L/f'{mode}.{part}.done',dict(total=total,finished=time.time()))
    print('COMPLETE',mode,part,flush=True)
if __name__=='__main__':
    with (X/f'{mode}.{part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        worker()

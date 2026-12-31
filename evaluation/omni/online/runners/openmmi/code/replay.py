"""Replay OmniMMI proactive alerting with the configured visual checkpoint."""
import fcntl
import hashlib
from importlib import import_module
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dependencies/omnimmi_duplex'))
from audit import events, pa_summary
from base import D, read, runtime, save
from venus_merged import checkpoint_directory, init_merged_duplex, load_merged_checkpoint, merged_manifest

M = checkpoint_directory(os.environ['WT'])
proof = read(Path(os.environ['RUN']) / 'CHECKPOINT_VERIFIED.json')
manifest = merged_manifest(M)
if not proof['verified'] or any(proof[key] != value for key, value in manifest.items()):
    raise ValueError('The configured checkpoint differs from the verified model')
sha = manifest['checkpoint_sha256']
sys_prompt = Path('__VENUS_OMNIMMI_SYSTEM_PROMPT__').read_text(encoding='utf-8').rstrip('\r\n')
assert 'Streaming unit duration: 500 ms.' in sys_prompt
rows=read(D/'proactive_alerting.json')
assert len(rows)==200
out=Path(os.environ['RUN'])
local=Path(os.environ['LOG'])
prompts={500:sys_prompt}
meta=dict(model=str(M),index_sha256=sha,system=sys_prompt,fps=2,step_ms=500,first_chunk_ms=535,max_frames=16,kv=[8000,6000],visual_only=True,max_speak=128)
def folder(ms):return out/f'ms{ms}'
def path(ms,i):return folder(ms)/'pa_v'/f'pa-{i:04}.json'
def check(r,ms,i):
 n=8000//ms
 assert r['index_sha256']==sha and r['model']==str(M) and r['sample_id']==f'pa-{i:04}' and r['arm']=='pa_v' and r['system']==prompts[ms]
 assert all(r[k]==rows[i][k] for k in ('video','answer','question'))
 assert r['step_ms']==ms and r['max_frames']==n and r['visual_only']
 assert len(r['trace'])==math.ceil(r['info']['duration_ms']/ms)
 assert all(t['t']==min((j+1)*ms,r['info']['duration_ms'])/1000 and 0<t['frames']<=n for j,t in enumerate(r['trace']))
 assert events(r['trace'])==r['events'] and [e['start'] for e in r['events']]==r['response_times_seconds']
def worker(ms,card,limit=None):
 n=8000//ms
 prompt=prompts[ms]
 runtime()
 from audio_compat import bridge
 bridge()
 import torch
 from visual import VisualReplay, frames, probe
 # Visual replay uses standard PyTorch by default. A custom device runtime
 # can supply its own operator setup and CPU audio placement hooks.
 adapter_name = os.getenv("VENUS_OPENMMI_DEVICE_ADAPTER")
 adapter = import_module(adapter_name) if adapter_name else None
 if adapter is not None:
  adapter.install_native_operators(torch)
 merged = load_merged_checkpoint(M, with_talker=False)
 model = merged.thinker.cuda()
 if adapter is not None:
  adapter.attach_cpu_audio(model, torch)
 model.resampler.attn.register_forward_pre_hook(
     lambda module, args, kwargs: (args, {**kwargs, "need_weights": False}), with_kwargs=True)
 duplex = init_merged_duplex(
     merged, generate_audio=False, ls_mode="explicit", force_listen_count=0,
     chunk_ms=ms, first_chunk_ms=ms + 35, sliding_window_mode="basic",
     basic_window_high_tokens=8000, basic_window_low_tokens=6000)
 import transformers,inspect
 assert torch.cuda.device_count()==1 and transformers.__version__=='4.57.1'
 actual=Path(inspect.getfile(type(duplex)))
 assert hashlib.sha256(actual.read_bytes()).hexdigest()==proof['checkpoint_files']['modeling_thinker.py'],actual
 save(local/f'engine_{card}.json',dict(card=card,pid=os.getpid(),device=torch.cuda.get_device_name(0),torch=str(torch.__version__),transformers=transformers.__version__,checkpoint=str(M),source=str(M),modeling=str(actual),implementation=type(duplex).__name__,time=time.time()))
 assert (duplex.CHUNK_MS,duplex.FIRST_CHUNK_MS)==(ms,ms+35)
 print('ready',card,ms,M,flush=True)
 with torch.inference_mode():
  for i,row in enumerate(rows[:limit]):
   dst=path(ms,i)
   if dst.exists():continue
   with (local/f'{ms}-{i}.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:continue
    if dst.exists():continue
    video=D/'videos'/row['video']
    info=probe(video)
    engine=VisualReplay(duplex,prompt,n)
    trace=[]
    try:
     with frames(video,info,ms) as stream:
      for j,image in enumerate(stream):
       t=min((j+1)*ms,info['duration_ms'])
       step=engine.step(image,row['question'] if j==0 else None)
       trace.append(dict(t=t/1000,**step))
       if j%50==0:print('tick',i,n,j+1,step['frames'])
    finally:engine.close()
    ev=events(trace)
    r=dict(row,arm='pa_v',sample_id=f'pa-{i:04}',model=str(M),index_sha256=sha,step_ms=ms,first_chunk_ms=ms+35,system=prompt,info=info,events=ev,response_times_seconds=[e['start'] for e in ev],trace=trace,max_frames=n,visual_only=True)
    check(r,ms,i)
    save(dst,r)
    print(time.strftime('%T'),'saved',i,n,r['response_times_seconds'])
if __name__=='__main__':
 if sys.argv[1]=='worker':
  worker(500,int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv) > 3 else None)

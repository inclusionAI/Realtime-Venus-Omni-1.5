"""Verify native audio playback and its decision clock for the current run."""
import json
import wave

import numpy as np

from infer import check_case, transitions
from playout import render
from protocol import MANIFEST, count_steps, digest, fingerprint, matches_protocol, read


def wav(p):
    with wave.open(str(p)) as f:
        assert (f.getsampwidth(),f.getnchannels(),f.getframerate())==(2,1,24000)
        x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
        assert len(x)==f.getnframes()
        return x
def source(run,r):
    n=r['output_name']
    folder=run/'inference'/n
    spec=read(run/'protocol.json')
    if (spec["source"]["kind"] != "native"
            or not matches_protocol(spec)
            or spec["manifest_sha256"] != digest(MANIFEST)):
        raise ValueError(f"Incompatible inference protocol at {run}")
    rc=check_case(folder,spec['id'],spec['model']['key'],check_wave=True)
    ev=[json.loads(t) for t in (folder/'events.jsonl').read_bytes().splitlines()]
    assert rc['steps']==len(ev)==count_steps(rc['duration'],500)
    raw=wav(folder/'alignment_input/output.wav')
    if rc['returned_samples']==0:assert len(raw)==1 and raw[0]==0;raw=raw[:0]
    played=wav(folder/'output.wav')
    pcm,h,a,t=render(ev,raw,500,rc['duration'])
    assert len(raw)==rc['returned_samples'] and np.array_equal(pcm,played),n
    assert h==read(folder/'playout.json') and a==read(folder/'alignment_input/wav_transcript.json') and t==read(folder/'wav_transcript.json'),n
    assert len(raw)-h['dropped']==rc['played_samples'] and np.count_nonzero(pcm)==rc['nonzero_samples']
    for e in ev:
        transitions(e)
        assert e['decision_time']==min((e['index']+1)*.5,rc['duration'])
        assert e['frame_pts'] is None or e['frame_pts']<=e['decision_time']+1e-6
    keys='index input_start decision_time frame_pts input_samples listen eot text interrupted'.split()
    return dict(wav=rc['wav_sha256'],events=rc['trace_sha256'],raw=digest(folder/'alignment_input/output.wav'),steps=len(ev),
                played=rc['played_samples'],generated=len(raw),loss=h['losses'],text_steps=rc['text_steps'],
                text_actions=fingerprint([[e[k] for k in keys] for e in ev]),input=fingerprint([[e[k] for k in keys[:5]] for e in ev]))

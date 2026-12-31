"""Place returned samples on the official block-start clock and retain their provenance."""
from collections import Counter, defaultdict, deque
import math
import wave
import numpy as np
from protocol import OUTPUT_RATE, PACKET_CAP

RATE = OUTPUT_RATE


def write_wave(path, audio):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path),'wb') as w:
        w.setparams((1,2,RATE,0,'NONE','not compressed'))
        w.writeframes(np.asarray(audio,dtype='<i2').tobytes())


def render(events, audio, ms, duration):
    step=ms*RATE//1000
    rendered=np.zeros(math.ceil(duration-1e-8)*RATE,dtype='<i2')
    cursor=0
    active=None
    turns=[]
    spans=[]
    queue=deque()
    losses=Counter()

    def cancel(why, eligible):
        retained=deque()
        while queue:
            t,a,n=queue.popleft()
            if eligible(t):
                losses[why]+=n
            else:
                retained.append((t,a,n))
        queue.extend(retained)

    def advance(until):
        nonlocal cursor
        while queue and cursor<until:
            t,a,n=queue.popleft()
            take=min(n,until-cursor)
            rendered[cursor:cursor+take]=audio[a:a+take]
            spans.append(dict(turn=t,raw_start=a,play_start=cursor,samples=take))
            cursor+=take
            if take<n:
                queue.appendleft((t,a+take,n-take))
        cursor=until

    raw_cursor=0
    for i,e in enumerate(events):
        assert e['index']==i and e['raw_start']==raw_cursor
        at=i*step
        advance(at)
        if e['interrupted']:
            cancel('native_interrupt',lambda t:True)
            active=None
        if e['listen']:
            if active is not None:
                cancel('open_turn_listen',lambda t:t==active['turn'])
                active=None
            assert e['pcm_samples']==0
            e['turn']=None
            continue
        if active is None:
            active=dict(turn=len(turns)+1,raw_start=raw_cursor,raw_end=raw_cursor,parts=[],has_voice=False)
            turns.append(active)
        tid=active['turn']
        e['turn']=tid
        active['parts'].append(e['text'])
        size=e['pcm_samples']
        raw_cursor+=size
        active['raw_end']=raw_cursor
        if size:
            n=size if e['eot'] else min(size,PACKET_CAP)
            losses['packet_cap']+=size-n
            if not active['has_voice'] and np.any(audio[e['raw_start']:e['raw_start']+n]):
                cancel('new_turn_pcm',lambda t:t!=tid)
                active['has_voice']=True
            queue.append((tid,e['raw_start'],n))
        if e['eot']:
            active=None
    advance(len(rendered))
    cancel('file_end',lambda t:True)
    assert raw_cursor==len(audio)
    played=sum(s['samples'] for s in spans)
    assert played+sum(losses.values())==raw_cursor
    by_turn=defaultdict(list)
    for span in spans:
        by_turn[span['turn']].append(span)
    raw_chunks=[]; audible_chunks=[]
    for t in turns:
        text=''.join(t['parts']).strip()
        if not text or t['raw_end']<=t['raw_start']:continue
        raw_chunks.append(dict(turn=t['turn'],text=text,timestamp=[t['raw_start']/RATE,t['raw_end']/RATE]))
        ss=by_turn[t['turn']]
        if ss and t['has_voice']:
            audible_chunks.append(dict(turn=t['turn'],text=text,timestamp=[ss[0]['play_start']/RATE,
                                        (ss[-1]['play_start']+ss[-1]['samples'])/RATE]))
    def transcript(ch):
        return dict(text=' '.join(c['text'] for c in ch),chunks=ch)
    return rendered,dict(sample_rate=RATE,spans=spans,dropped=sum(losses.values()),losses=dict(losses)),transcript(raw_chunks),transcript(audible_chunks)

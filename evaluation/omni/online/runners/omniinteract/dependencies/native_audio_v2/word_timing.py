"""Physical time guards for native speech. Times are in seconds, support in PCM samples."""
import math
import unicodedata
from collections import defaultdict,Counter

def samples(t,hz):
    t=float(t)
    if not math.isfinite(t):
        raise ValueError("Non-finite timestamp")
    return round(t*hz)

def support(playout):
    hz=playout['sample_rate']
    if type(hz) is not int or hz<=0:raise ValueError('Invalid sample rate')
    spans=defaultdict(list)
    end=0
    for x in playout['spans']:
        left=x['play_start'];right=left+x['samples']
        if not (end<=left<right):raise ValueError('Overlapping or empty PCM spans')
        runs=spans[x['turn']]
        if runs and runs[-1][1]==left:runs[-1][1]=right
        else:runs.append([left,right])
        end=right
    return hz,spans

def interval(chunk,clock):
    hz,turns=clock
    l,r=[samples(t,hz) for t in chunk['timestamp']]
    candidates=[k for k,v in turns.items() if v[0][0]<=l<r<=v[-1][1] and ('turn' not in chunk or chunk['turn']==k)]
    if len(candidates)!=1:raise ValueError(f'Cannot map {l}:{r} to a unique output turn')
    key=candidates[0]
    return hz,key,turns[key]

def locate(w,iv):
    hz,_,runs=iv
    a,b=samples(w['start'],hz),samples(w['end'],hz)
    if a>b or float(w['end'])<float(w['start']):raise ValueError('Reversed word interval')
    for i,j in runs:
        if i<=a<j:
            if b<=j:return 'ok',j
            if b-j<=round(.08*hz):return 'small_end',j
            return 'long_end',j
    return 'outside',None

def check(chunk,clock):
    iv=interval(chunk,clock);l,r=chunk['timestamp']
    last=-math.inf
    for w in chunk['aligned_words']:
        if not (last<=w['start'] and l<=w['start']<=w['end']<=r and locate(w,iv)[0]=='ok'):
            raise ValueError(f'Word outside PCM support in turn {iv[1]}: {w}')
        last=w['start']

def clean(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',str(s)).casefold() if c.isalnum())

def join_text(tokens):
    out=''
    for value in tokens:
        token=value.strip()
        if not token:continue
        if out and out[-1].isascii() and out[-1].isalnum() and token[0].isascii() and token[0].isalnum():out+=' '
        out+=token
    return out

def excerpts(text,words,groups):
    """Retain punctuation for lossless tokenizations. Never invent text missing from word spans."""
    groups=list(groups)
    if not groups:return []
    if len(groups)==1 and groups[0]==list(range(len(words))):return [text]
    positions=[];cursor=0
    for word in words:
        token=word['text'].strip()
        idx=text.lower().find(token.lower(),cursor) if token else -1
        if idx<0 or clean(text[cursor:idx]):break
        positions.append(idx);cursor=idx+len(token)
    if len(positions)==len(words) and not clean(text[cursor:]):
        positions[0]=0;positions.append(len(text))
        def segment(g):
            if g==list(range(g[0],g[-1]+1)):
                return text[positions[g[0]]:positions[g[-1]+1]].strip()
            return ''.join(text[positions[i]:positions[i+1]] for i in g).strip()
        return [segment(g) for g in groups]
    return [join_text(words[i]['text'] for i in g) for g in groups]

def repair(chunk,clock):
    """Trim small end overruns and record unsupported words."""
    iv=interval(chunk,clock)
    hz,turn,runs=iv;words=chunk.get('aligned_words') or []
    if not words and clean(chunk.get('text','')):raise ValueError('Missing word timestamps for native audio')
    if any(b['start']<a['start'] for a,b in zip(words,words[1:])):raise ValueError('Non-monotone words')
    status={i:locate(w,iv) for i,w in enumerate(words)}
    stats=Counter(input=len(words))
    reasons={};repaired={}
    for i,w in enumerate(words):
        kind,edge=status[i];stats[kind]+=1
        if kind=='ok':repaired[i]=dict(w)
        elif kind=='small_end':
            repaired[i]=dict(w,end=edge/hz)
            reasons[i]='shorten_end'
    pending=set(range(len(words)))-repaired.keys()
    for i in pending:reasons[i]='exclude'
    stats['excluded']=len(pending)
    ids=sorted(repaired);stats['kept']=len(ids)
    assert stats['kept']+stats['excluded']==len(words)
    changes=[dict(index=i,original=words[i],new=repaired.get(i),reason=reasons[i],status=status[i][0]) for i in sorted(reasons)]
    info=dict(turn=turn,stats=dict(stats),changes=changes)
    if not ids:return None,info
    result=dict(chunk,aligned_words=[repaired[i] for i in ids],text=excerpts(chunk['text'],words,[ids])[0])
    check(result,clock)
    return result,info

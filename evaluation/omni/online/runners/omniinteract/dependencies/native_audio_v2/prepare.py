"""Prepare bounded response texts from existing OmniInteract Native Audio results."""
import os, json, hashlib
from pathlib import Path as P
from collections import Counter
from word_timing import support,repair
from tempfile import NamedTemporaryFile
def read(f):return json.loads(P(f).read_bytes())
def sha(f):
    h=hashlib.sha256()
    with P(f).open('rb') as g:
        for b in iter(lambda:g.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def save(f,z):
    f=P(f);f.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile('w',encoding='utf-8',dir=f.parent,delete=False) as g:
        json.dump(z,g,ensure_ascii=False,allow_nan=False);g.write('\n')
    os.replace(g.name,f)
def bounded(root,play):
    clock=support(play);stats=Counter();audit=[];out=[]
    for i,t in enumerate(root['chunks']):
        x,rec=repair(t,clock)
        stats.update(rec['stats']);audit.append(dict(chunk=i,**rec))
        if x is not None:
            out.append(x)
    return dict(text=' '.join(t['text'] for t in out),chunks=out),dict(stats=dict(stats),chunks=audit)

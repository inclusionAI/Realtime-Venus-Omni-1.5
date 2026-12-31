"""Check or project word times from the generated PCM onto the actual playout clock."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import wave


def read(path):
    return json.loads(Path(path).read_text())

def save(path, obj):
    path = Path(path)
    temp = path.with_name(path.name+".pending")
    temp.write_text(json.dumps(obj,ensure_ascii=False)+"\n")
    temp.replace(path)

def make_spans(play):
    runs = defaultdict(list)
    for s in play["spans"]:
        raw, at, count = s["raw_start"], s["play_start"], s["samples"]
        prev = runs[s["turn"]]
        if prev and prev[-1][1]==raw and prev[-1][2]+prev[-1][1]-prev[-1][0]==at:
            prev[-1][1] += count
        else:
            prev.append([raw,raw+count,at])
    return runs

def to_play(spans, a, b):
    if b<a:
        return None
    for i,(start,end,at) in enumerate(spans):
        if not start <= a < end:
            continue
        t0 = at+a-start
        covered = end
        at_last = at
        start_last = start
        j=i
        while b>covered:
            j+=1
            if j>=len(spans) or spans[j][0]!=covered:
                return None
            start_last,covered,at_last = spans[j]
        return t0,at_last+b-start_last
    return None

def original_excerpt(native, words, keep):
    if len(keep)==len(words):
        return native
    positions=[]
    at=0
    for word in words:
        token=word["text"].strip()
        match=re.search(re.escape(token),native[at:],flags=re.I) if token else None
        if match is None:
            positions=[]
            break
        begin=at+match.start()
        at+=match.end()
        positions.append((begin,at))
    if positions and keep==list(range(keep[0],keep[-1]+1)):
        left=0 if keep[0]==0 else positions[keep[0]][0]
        right=len(native) if keep[-1]==len(words)-1 else positions[keep[-1]][1]
        return native[left:right].strip()
    result=""
    for idx in keep:
        token=words[idx]["text"].strip()
        if result and token and result[-1].isascii() and result[-1].isalnum() and token[0].isascii() and token[0].isalnum():
            result+=" "
        result+=token
    return result

def project_case(case):
    raw=case/"alignment_input"
    source=read(raw/"wav_transcript.json")
    aligned=read(raw/"wav_transcript_aligned.json")
    raw_by_time={tuple(t["timestamp"]):t for t in source["chunks"]}
    if len(aligned["chunks"]) != len(raw_by_time):
        raise ValueError(f"incomplete alignment for {case}: {len(aligned['chunks'])}/{len(raw_by_time)}")
    playout=read(case/"playout.json")
    rate=playout["sample_rate"]
    spans=make_spans(playout)
    with wave.open(str(raw/"output.wav"),"rb") as f:
        n=f.getnframes()
        if f.getframerate()!=rate or (raw/"output.wav").stat().st_size!=44+2*n:
            raise ValueError(f"invalid raw WAV {case}")
    chunks=[]
    total=audible=points=0
    for seg in aligned["chunks"]:
        native=raw_by_time[tuple(seg["timestamp"])]
        played=spans[native["turn"]]
        words=seg["aligned_words"]
        if not words and played and any(c.isalnum() for c in native["text"]):
            raise ValueError(f"empty word alignment for nonempty utterance {case} {native['turn']}")
        total+=len(words)
        keep=[]
        included=[]
        for i,word in enumerate(words):
            a,b=(round(word[k]*rate) for k in ("start","end"))
            if a<round(native["timestamp"][0]*rate) or b>round(native["timestamp"][1]*rate)+rate//50:
                # Words that the aligner puts outside the generated utterance
                # cannot contribute evidence of an audible response.
                continue
            position=to_play(played,a,b)
            if position is None:
                continue
            ta,tb=position
            points+=int(a==b)
            included.append({"text":word["text"],"start":round(ta/rate,3),"end":round(tb/rate,3)})
            keep.append(i)
        if not keep:
            continue
        prefix=original_excerpt(native["text"],words,keep)
        if not prefix:
            continue
        audible+=len(keep)
        # Word timestamps have 80 ms resolution. A zero-width time can occur
        # inside real audio. Keep that word and give the chunk a valid extent.
        start=included[0]["start"]
        end=included[-1]["end"]
        if end<=start:
            right=max(at+(r-l) for l,r,at in played)/rate
            end=min(right,start+0.001)
            if end<=start:
                start=max(0.,end-0.001)
        chunks.append({"text":prefix,"timestamp":[start,end],"aligned_words":included})
    save(case/"wav_transcript_aligned.json",{"text":" ".join(c["text"] for c in chunks),"chunks":chunks})
    stats={"raw_words":total,"audible_words":audible,"unplayed_words":total-audible,"point_words":points}
    save(case/"alignment_receipt.json",stats)
    return stats

def check_smoke(root, tag):
    done=sorted(root.glob("*/*/*/.done")) if tag=="probe" else sorted(root.glob("*/inference/1q1a/videos__0099/.done"))
    if len(done)!=3:
        raise ValueError(f"expected all three smoke rows, got {len(done)}")
    records=[]
    for marker in done:
        case=marker.parent
        data=read(marker)
        ms=data["chunk_ms"]
        with (case/"events.jsonl").open() as f:
            events=[json.loads(l) for l in f]
        if len(events)!=math.ceil(data["duration"]*1000/ms-1e-8) or not events:
            raise ValueError("wrong decision count")
        for idx,e in enumerate(events):
            end=min(data["duration"],(idx+1)*ms/1000)
            if abs(e["decision_time"]-end)>1e-6 or e["index"]!=idx:
                raise ValueError("invalid decision clock")
            if e["frame_pts"] is None or e["frame_pts"]>e["input_start"]+1e-6:
                raise ValueError("invalid visual timestamp")
            if idx<len(events)-1 and e["input_samples"]!=ms*16:
                raise ValueError("incomplete interior audio block")
        projected=project_case(case)
        if data["speak_steps"]<1 or data["nonzero_samples"]<1 or projected["audible_words"]<1:
            raise ValueError(f"smoke did not exercise actual speech {case}")
        with wave.open(str(case/"output.wav"),"rb") as wav:
            if wav.getnframes()!=round(data["duration"]*wav.getframerate()):
                raise ValueError("wrong playback length")
        records.append({"checkpoint":data["adapter_sha256"][:12],"ms":ms,"steps":len(events),
                        "duration":data["duration"],"nonzero_pcm":data["nonzero_samples"],**projected})
    return records

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--tag",choices=["probe","pilot"],required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    results=check_smoke(args.root,args.tag)
    save(args.out,results)
    print(json.dumps(results),flush=True)

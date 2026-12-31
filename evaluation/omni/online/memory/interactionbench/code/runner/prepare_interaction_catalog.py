"""Build the InteractionBench inference catalog from public task fields and frame timestamps.

Export the question, options and timing fields for inference. Record the
annotation and answer-key paths and checksums in the scoring manifest.
"""
from __future__ import annotations
import argparse
import bisect
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace,ModuleType
from interaction_protocol import *

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/'official'))
# Import the exact public prompt/data modules without the upstream package's
# eager model/judge registry imports; no model or judge is needed to render.
package=ModuleType('interactionbench');package.__path__=[str(H/'official/interactionbench')]
sys.modules.setdefault('interactionbench',package)
from interactionbench.prompts import hint_for,format_question
DATA=B/'sources/interactionbench'
SPLIT=B/'codes/interactionbench/benchmark/splits/all1060.txt'
PTS = Path("__VENUS_INTERACTION_MEDIA_PTS__")

def build():
    options_path=DATA/'mcq/mcq_options_v4.jsonl'
    assert sha(options_path)=='__VENUS_MEMORY_SHA256_007__'
    assert sha(SPLIT)=='__VENUS_MEMORY_SHA256_008__'
    ids=[x.strip() for x in SPLIT.read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(ids)==len(set(ids))==1060
    wanted=set(ids)
    options={x['item_id']:x for x in (json.loads(s) for s in options_path.read_text().splitlines() if s.strip())}
    assert len(options)==688 and set(options)<=wanted
    source_files={str(options_path):sha(options_path),str(SPLIT):sha(SPLIT)}
    for file in sorted((H/'official').rglob('*.py')):source_files[str(file)]=sha(file)
    items={};gold_annotations={};metadata_files={};missing=[];stats=Counter()
    for ann in sorted((DATA/'annotations').glob('*/*.json')):
        raw=json.loads(ann.read_bytes());vid=raw.get('video_id') or ann.stem
        domain=raw.get('domain') or raw.get('category') or ann.parent.name
        selected=[(i,x) for i,x in enumerate(raw.get('items') or []) if f'{vid}#{i}' in wanted]
        if not selected:continue
        duration=float(raw['duration_s']);video=DATA/'videos'/domain/(vid+'.mp4')
        assert video.is_file() and video.stat().st_size>0
        meta_path=PTS/'videos'/domain/(vid+'.json')
        if not meta_path.exists():missing.append(str(meta_path));continue
        meta=json.loads(meta_path.read_bytes());s=video.stat()
        assert meta['verified'] and meta['average_FPS_used_for_indexing'] is False
        identity=meta['identity']
        assert Path(identity['path'])==video and identity['bytes']==s.st_size and identity['mtime_ns']==s.st_mtime_ns
        assert identity['annotation_sha256']==sha(ann)
        starts=meta['frame_start_times_s'];ends=meta['frame_end_times_s']
        assert len(starts)==len(ends)==meta['frame_count'] and starts[0]==0.
        assert all(a<=b for a,b in zip(starts,starts[1:]))
        assert all(a<=b for a,b in zip(starts,ends))
        eof=float(meta['normalized_source_EOF_s']);assert eof>0 and ends[-1]==eof
        video_projection=dict(path=str(video),source_size=s.st_size,source_mtime_ns=s.st_mtime_ns,
            metadata_path=str(meta_path),metadata_sha256=sha(meta_path),total_frames=len(starts),source_eof=eof,
            codec=meta['codec'],timestamp_backend=meta['backend'])
        # Record the raw annotation checksum in the scoring manifest.
        # The inference catalog records the frame metadata checksum.
        source_files[str(meta_path)]=sha(meta_path)
        gold_annotations[str(ann)]=sha(ann);metadata_files[str(meta_path)]=sha(meta_path)
        stats['videos']+=1;stats['codec_'+str(meta['codec'])]+=1
        for index,entry in selected:
            iid=f'{vid}#{index}';question=str(entry['question']);time_type=entry['time_type'];q=float(entry.get('question_time_s') or 0.)
            assert question.strip() and time_type in ('A','B','C') and 0<=q<=duration
            public_question=format_question(SimpleNamespace(question=question),options.get(iid))
            public_rule=hint_for(str(entry.get('capability') or 'UNKNOWN'),'default')
            item=dict(item_id=iid,video_id=vid,item_index=index,domain=domain,video=video_projection,
                time_type=time_type,question_time_s=q,duration_s=duration,question=public_question,
                public_task_rule=public_rule,mcq_options_present=iid in options,units=[])
            previous=0.;released=False;prior_index=-1
            for unit_index,end in enumerate(decision_ticks(duration,q,time_type,eof)):
                sample=(previous+end)/2.;lookup=min(sample,eof)
                source_index=bisect.bisect_right(starts,lookup)-1
                assert source_index>=0
                visible=time_type!='A' or end>=q
                unit=dict(unit_index=unit_index,start=previous,end=end,partial_interval=end-previous<STEP_SECONDS,
                    sample_time=sample,source_frame_index=source_index,source_frame_time=starts[source_index],
                    source_frame_pts_raw=starts[source_index]+meta['raw_first_start_s'],
                    source_frame_reused=source_index==prior_index,EOF_hold=sample>=eof,
                    question_visible=visible,task_release_event=visible and not released,task_refresh=False)
                item['units'].append(unit);stats['units']+=1
                stats['repeated_source_frames']+=unit['source_frame_reused'];stats['EOF_hold_units']+=unit['EOF_hold']
                released=released or visible;previous=end;prior_index=source_index
            stats['type_'+time_type]+=1;stats['A_question_after_source_EOF']+=time_type=='A' and q>eof
            assert iid not in items;items[iid]=item
    if missing:
        raise RuntimeError(json.dumps(dict(reason='True decoded-frame PTS audit is still running',missing_count=len(missing),
            prepared_items=len(items),example_missing=missing[:5]),ensure_ascii=False))
    assert set(items)==wanted and stats['videos']==812
    ordered=[items[i] for i in ids]
    av1=[x for x in ordered if x['video_id']=='-6QYAYbS6eU']
    assert av1 and av1[0]['video']['codec']=='av1'
    # Selected independently by select_smoke_items.py from the public snapshot.
    # Only IDs enter this gold-free inference catalog, never selection labels.
    smoke=['-6QYAYbS6eU#0','2N_O3FGwyeo#0','x_TQqlxbMvA#0','U8Qz7K0LP_o#0',
        'yozkwh0XUkQ#0','8hgNWxPO1ys#0','3Ri6y4iyRoE#0','ayZCEywfjoA#0',
        'aWkEJ5_EhtI#0','ULtARtzywBI#0','3SR7ldOiJcE#0','4S6K3SqK-4s#0']
    assert len(smoke)==len(set(smoke))==12 and set(smoke)<=set(items)
    result=dict(protocol=PROTOCOL,family=FAMILY,expected_samples=1060,visual_fps=FPS,native_chunk_ms=CHUNK_MS,
        native_first_chunk_ms=FIRST_CHUNK_MS,context_max_units=CONTEXT_UNITS,
        context_previous_max_tokens=PREVIOUS_TEXT_LIMIT,text_history_policy=TEXT_HISTORY_POLICY,visual_history_s=HISTORY_SECONDS,
        system_prompt=SYSTEM_PROMPT,system_prompt_sha256=SYSTEM_SHA256,items=ordered,smoke_ids=smoke,source_files=source_files,
        source_metadata_files=metadata_files,statistics=dict(stats),
        input_policy=dict(task_release='A at first global decision end>=public question_time; BC at t0',
            persistent_task='question/options injected exactly once at task_release_event; no text on subsequent chunks; original Q and all responses retained in separate text KV spans',
            frame_sampling='one latest actual decoded-frame PTS <= interval midpoint, annotation decision horizon',
            EOF_policy='last actually seen frame held after decoded video EOF, explicit EOF_hold/reuse flags; qtime unchanged',
            trigger='actual native is_listen; no hard pre-A silence or forced speech',
            utterances='native first-speak segment policy; original first/full time and incremental content retained',
            native_system=f'actual training default plus{CHUNK_MS}ms; no task in protected system',
            native_history=(f'{LIVE_SECONDS} seconds of recent media at {FPS} FPS, plus a history visual budget '
                            f'equivalent to {HISTORY_SECONDS-LIVE_SECONDS} seconds. '
                            'Question and answer states are retained with RoPE reanchoring.'),
            official_public_policy='capability hint omitted from native model inputs'),
        GT_not_in_inference_catalog=True)
    validate_catalog(result)
    key=DATA/'mcq/mcq_key_v4.jsonl'
    assert sha(key)=='__VENUS_MEMORY_SHA256_009__'
    atomic_new(CONTROL/'SCORING_SOURCE_PROJECTION.json',dict(scoring_only=True,never_read_by_native_worker=True,
        annotations=gold_annotations,mcq_key=dict(path=str(key),sha256=sha(key)),inference_options_sha256=sha(options_path)))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=CATALOG_DEFAULT);a=p.parse_args()
    result=build();atomic_new(a.output,result)
    print(json.dumps(dict(verified_catalog=True,path=str(a.output),sha256=sha(a.output),statistics=result['statistics'],smoke_ids=result['smoke_ids'])),flush=True)

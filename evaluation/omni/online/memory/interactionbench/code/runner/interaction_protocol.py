"""Explicit causal native InteractionBench protocol; no model loading here."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path

FPS = 2
if os.environ.get('INTERACTION_FPS', '2') != '2':
    raise ValueError('This evaluation uses 2 FPS and 500 ms units')
FAMILY = f'interaction_duplex_w8s_{FPS}fps_taskonce_qahistory_firstspeak_no_task_hint_20261201'
PROTOCOL = f'interaction_native_duplex_w12s_{FPS}fps_taskonce_qahistory_firstspeak_no_task_hint_20261201'
CHUNK_MS = 500
FIRST_CHUNK_MS = CHUNK_MS + 35
STEP_SECONDS = 1.0 / FPS
HISTORY_SECONDS = 12
LIVE_SECONDS = 6
CONTEXT_UNITS = HISTORY_SECONDS * FPS
PREVIOUS_TEXT_LIMIT = 0
TEXT_HISTORY_POLICY = 'all_task_and_response_text_kv_reanchored_media_12s'
IMPLEMENTATION_REVISION = 'taskonce_qahistory_firstspeak_no_task_hint_20261201'
SYSTEM_PROMPT = f'Streaming Omni Conversation.\nStreaming unit duration: {CHUNK_MS} ms.'
SYSTEM_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
B = Path('__VENUS_BENCHMARK_ROOT__')
CONTROL = B / 'results/control' / FAMILY
CATALOG_DEFAULT = CONTROL / 'INPUT_CATALOG.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def atomic_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==data,'Immutable artifact changed: '+str(path)
        return
    import os
    temporary=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temporary.write_bytes(data);assert not path.exists();temporary.replace(path)

def safe_id(item_id):
    return hashlib.sha256(item_id.encode()).hexdigest()+'.json'

def verify_text_prefill(duplex,text):
    ids=duplex.tokenizer.encode(text,add_special_tokens=False) if text is not None else []
    actual=list(duplex._current_unit_prefill_tokens)
    if ids:assert actual[-len(ids):]==ids,'Actual native task tokens do not match the released user input'
    assert duplex.pending_logits is not None and duplex.current_mode=='VISION'
    return dict(expected_text=text,expected_text_sha256=hashlib.sha256(text.encode()).hexdigest() if text is not None else None,
        text_token_count=len(ids),actual_text_token_ids=actual[-len(ids):] if ids else [],
        actual_text_token_ids_sha256=digest(ids),actual_full_prefill_schema_sha256=digest(actual),
        actual_native_schema_suffix_matches=True,decision_logits_after_text=True,canonical_source_text_is_last_feed=True)

def decision_ticks(duration,question_time,time_type,source_eof):
    assert time_type in ('A','B','C')
    assert all(math.isfinite(float(x)) for x in (duration,question_time,source_eof))
    assert duration>0 and source_eof>0 and question_time>=0
    # Official decision horizon is annotation time. A few public questions are
    # milliseconds after the last decoded frame; retain that question and hold
    # the last actually observed frame, never move its release time backwards.
    end=float(duration)
    if time_type=='A':
        assert question_time<=end
        end=min(end,question_time+10.)
    ticks=[t/FPS for t in range(1,math.floor(end*FPS)+1)]
    if not ticks or end>ticks[-1]:ticks.append(end)
    assert ticks and all(a<b for a,b in zip([0.]+ticks,ticks))
    assert ticks[-1]==end and all(0<b-a<=STEP_SECONDS for a,b in zip([0.]+ticks,ticks))
    return ticks

def render_task(item,unit):
    """Inject the released task once; never refresh it on later visual chunks."""
    if not unit['task_release_event']:
        return None
    assert unit['question_visible'] and not unit['task_refresh']
    def seconds(t):return format(float(t),'.9f').rstrip('0').rstrip('.')
    current='Current stream time: '+seconds(unit['end'])+'s.\n\n'
    if item['time_type']=='A':
        lead='The user JUST asked at '+seconds(item['question_time_s'])+'s:\n\n'
    else:
        lead="User's standing request (given at the start of the stream):\n\n"
    return current+lead+'"'+item['question']+'"'

def validate_catalog(catalog):
    allowed_top={'protocol','family','expected_samples','visual_fps','native_chunk_ms','native_first_chunk_ms',
        'context_max_units','context_previous_max_tokens','text_history_policy','visual_history_s','system_prompt',
        'system_prompt_sha256','items','smoke_ids','source_files','source_metadata_files','statistics','input_policy',
        'GT_not_in_inference_catalog'}
    assert set(catalog)<=allowed_top,'Scoring-only or unknown data in inference catalog'
    assert catalog['protocol']==PROTOCOL and catalog['expected_samples']==1060
    assert catalog['family']==FAMILY
    assert catalog['visual_fps']==FPS and catalog['native_chunk_ms']==CHUNK_MS
    assert catalog['native_first_chunk_ms']==FIRST_CHUNK_MS
    assert catalog['context_max_units']==CONTEXT_UNITS
    assert catalog['context_previous_max_tokens']==PREVIOUS_TEXT_LIMIT
    assert catalog['text_history_policy']==TEXT_HISTORY_POLICY
    assert catalog['visual_history_s']==HISTORY_SECONDS
    assert catalog['system_prompt']==SYSTEM_PROMPT and catalog['system_prompt_sha256']==SYSTEM_SHA256
    items=catalog['items'];assert len(items)==1060
    assert len({r['item_id'] for r in items})==1060
    allowed={'item_id','video_id','item_index','domain','video','time_type','question_time_s','duration_s','question','public_task_rule','units','mcq_options_present'}
    video_allowed={'path','source_size','source_mtime_ns','metadata_path','metadata_sha256','total_frames','source_eof','codec','timestamp_backend'}
    unit_allowed={'unit_index','start','end','partial_interval','sample_time','source_frame_index','source_frame_time',
                  'source_frame_pts_raw','source_frame_reused','EOF_hold','question_visible','task_release_event','task_refresh'}
    for item in items:
        assert set(item)<=allowed and item['question'].strip() and item['public_task_rule'].strip()
        assert item['item_id']==str(item['video_id'])+'#'+str(item['item_index'])
        assert set(item['video'])==video_allowed
        assert item['time_type'] in ('A','B','C')
        ticks=decision_ticks(item['duration_s'],item['question_time_s'],item['time_type'],item['video']['source_eof'])
        assert [u['end'] for u in item['units']]==ticks
        previous_end=0.;released=False;prior_source=-1
        for index,u in enumerate(item['units']):
            assert set(u)==unit_allowed
            assert u['unit_index']==index and u['start']==previous_end and u['end']>u['start']
            assert u['partial_interval']==(u['end']-u['start']<STEP_SECONDS)
            assert u['source_frame_index']>=prior_source
            assert u['source_frame_reused']==(u['source_frame_index']==prior_source)
            assert 0<=u['source_frame_index']<item['video']['total_frames']
            assert 0<=u['source_frame_time']<=min(u['sample_time'],item['video']['source_eof'])
            assert u['sample_time']<=u['end']<=item['duration_s']
            assert u['EOF_hold']==(u['sample_time']>=item['video']['source_eof'])
            assert u['sample_time']==(u['start']+u['end'])/2.
            visible=item['time_type']!='A' or u['end']>=item['question_time_s']
            assert u['question_visible']==visible and u['task_release_event']==(visible and not released)
            assert u['task_refresh'] is False
            assert (render_task(item,u) is not None)==u['task_release_event']
            released=released or visible;previous_end=u['end'];prior_source=u['source_frame_index']
        assert released,'Every requested sample must release its public task'
        assert sum(u['task_release_event'] for u in item['units'])==1
    assert set(catalog['smoke_ids'])<={r['item_id'] for r in items}
    assert 3<=len(catalog['smoke_ids'])<=16
    assert len(set(catalog['smoke_ids']))==len(catalog['smoke_ids'])
    return True

def validate_native_row(row,item,tokenizer):
    """Verify task-once, selective-media KV receipts and raw native speech evidence."""
    from native_text_history_window import validate_history_receipt
    from native_utterances import NativeUtterances
    assert row['item_id']==item['item_id'] and row['complete'] is True
    assert row['protocol']==PROTOCOL and row['inference_item_projection_sha256']==digest(item)
    assert row['system_prompt_sha256']==SYSTEM_SHA256
    assert not any(k in row for k in ['answers','is_negative','auto_number','capability','mcq_answer','correct_letter','evidence_time_s'])
    reset=row['session_reset']
    assert reset['system_prompt']==SYSTEM_PROMPT and reset['system_prompt_sha256']==SYSTEM_SHA256
    assert reset['context_units']==CONTEXT_UNITS and reset['native_chunk_ms']==CHUNK_MS
    assert reset['native_first_chunk_ms']==FIRST_CHUNK_MS
    assert reset['context_previous_max_tokens']==PREVIOUS_TEXT_LIMIT
    assert reset['text_history_policy']==TEXT_HISTORY_POLICY
    assert reset['prefill_eviction_policy']=='selective_media_before_prefill_keep_all_task_response_text'
    assert reset['prepared_system_prompt']=='<|im_start|>system\n'+SYSTEM_PROMPT+'<|im_end|>'
    controls=row['native_control_token_ids']
    assert controls['turn_terminator_token_ids']==[tokenizer.convert_tokens_to_ids('<|turn_eos|>')]
    assert controls['unit_end_token_id']==tokenizer.convert_tokens_to_ids('</unit>')
    assert controls['chunk_terminator_token_ids']==[tokenizer.convert_tokens_to_ids(t) for t in ['<|listen|>','<|chunk_eos|>','<|chunk_tts_eos|>']]
    assert controls['chunk_speak_token_ids']==[tokenizer.convert_tokens_to_ids('<|speak|>')]
    canonical_special_ids=set(tokenizer.all_special_ids)
    for token in ('<unit>','</unit>','<image>','</image>','<slice>','</slice>',
                  '<|listen|>','<|speak|>','<|tts_bos|>','<|tts_eos|>',
                  '<|audio_start|>','<|audio_end|>','<|chunk_eos|>',
                  '<|chunk_tts_eos|>','<|turn_eos|>'):
        token_id=tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id!=tokenizer.unk_token_id:canonical_special_ids.add(token_id)
    canonical_special_ids.update(controls['turn_terminator_token_ids']+controls['chunk_terminator_token_ids']
        +controls['chunk_speak_token_ids']+[controls['unit_end_token_id']])
    builder=NativeUtterances(tokenizer,controls)
    history=row['history'];assert len(history)==len(item['units'])==row['n_polls']==len(row['poll_latencies'])
    input_projection=[];pre_a=[];evicted=0;question_ids=[];question_unit=None;all_text_spans=[];previous_after=None;expected_qa_stream=[]
    for index,(h,u) in enumerate(zip(history,item['units'])):
        assert h['unit']==u and h['latency_s']==row['poll_latencies'][index] and h['latency_s']>=0
        assert h['prefill']['success'] and h['prefill']['pending_logits_present'] and h['prefill']['native_mode']=='VISION'
        frame=h['actual_frame'];assert frame['source_frame_index']==u['source_frame_index']
        assert frame['source_frame_time']==u['source_frame_time'] and frame['source_frame_pts_raw']==u['source_frame_pts_raw']
        assert frame['source_frame_time']<=u['end']
        for image in [frame['source_image'],frame['fed_image']]:
            assert len(image['pixel_sha256'])==64 and len(image['size'])==2 and all(type(x)is int and x>0 for x in image['size'])
        text=render_task(item,u);ids=tokenizer.encode(text,add_special_tokens=False) if text is not None else []
        actual=h['actual_text_input'];assert actual['actual_text_token_ids']==ids and actual['text_token_count']==len(ids)
        assert actual['expected_text']==text and actual['actual_native_schema_suffix_matches'] and actual['decision_logits_after_text']
        assert h['prefill_kwargs']==dict(audio_waveform=None,frame_list_count=1,text_list=[text] if text is not None else None,max_slice_nums=1,batch_vision_feed=True)
        if u['task_release_event']:
            assert question_unit is None and ids
            question_ids=ids;question_unit=index
        receipt=h['text_history_receipt']
        checked=validate_history_receipt(receipt,unit=u,history_seconds=LIVE_SECONDS)
        assert checked['verified'] and receipt['policy']==TEXT_HISTORY_POLICY
        assert receipt['special_token_ids']==sorted(canonical_special_ids), 'History helper special IDs differ from canonical tokenizer/native controls'
        if previous_after is not None:assert receipt['before']==previous_after,'Native cache reset or mutated between units'
        previous_after=receipt['after']
        # Link eviction evidence to the first actual native prefill forward,
        # rather than accepting a cache that became bounded only afterwards.
        before_prefill=h['prefill']['selective_window_before_prefill']
        after_prefill=h['prefill']['selective_window_after_prefill']
        assert before_prefill['policy']==after_prefill['policy']==TEXT_HISTORY_POLICY
        assert before_prefill['before']==receipt['before']
        assert before_prefill['after']==receipt['after_eviction']
        assert before_prefill['evicted_media_units']==receipt['evicted_media_units']
        assert after_prefill['actual_prefill_feeds']==receipt['actual_prefill_feeds']
        assert after_prefill['native_schema']==receipt['native_prefill_schema']
        assert after_prefill['question_injected_this_unit']==receipt['question_injected_this_unit']==bool(ids)
        assert after_prefill['question_token_ids']==question_ids
        assert after_prefill['question_source_unit_id']==question_unit
        feeds=receipt['actual_prefill_feeds'];assert feeds
        assert feeds[0]['cache_start']==receipt['after_eviction']['cache_tokens']
        for left,right in zip(feeds,feeds[1:]):assert left['cache_end']==right['cache_start']
        assert all(feed['cache_end']>feed['cache_start'] for feed in feeds)
        assert feeds[-1]['return_logits'] and after_prefill['token_embedding_and_schema_verified']
        assert after_prefill['prefill_cache_tokens']==feeds[-1]['cache_end']
        assert all(length==feeds[-1]['cache_end'] for length in after_prefill['all_layer_cache_lengths'])
        reserved=receipt['after_eviction']['active_media_intervals']
        assert [x['unit_id'] for x in reserved]==receipt['active_media_unit_ids'][:-1]
        assert all(x['start']>=u['end']-LIVE_SECONDS-1e-9 and x['end']<=u['start'] for x in reserved)
        assert len(reserved)<=LIVE_SECONDS*FPS-1
        assert receipt['question_token_ids']==question_ids
        assert receipt['question_source_unit_id']==question_unit
        active=receipt['active_media_unit_ids']
        assert active and active==sorted(set(active)) and active[-1]==index
        assert len(active)<=LIVE_SECONDS*FPS
        assert all(0<=i<=index and item['units'][i]['start']>=u['end']-LIVE_SECONDS-1e-9 for i in active)
        assert all(item['units'][i]['end']<=u['end'] for i in active)
        assert receipt['after']['active_media_intervals']==[dict(unit_id=i,start=item['units'][i]['start'],end=item['units'][i]['end']) for i in active]
        # Every Q/A span remains byte-identical across selective image eviction.
        attached=receipt.get('attached_answer_spans', [])
        assert sum(len(span['token_ids']) for span in attached) == receipt['after'].get('history_attached_answer_tokens', 0)
        spans=sorted(receipt['kept_text_spans'] + attached, key=lambda span: span['source_unit_id'])
        prior=[(x['kind'],x['source_unit_id'],x['token_ids']) for x in all_text_spans]
        current=[(x['kind'],x['source_unit_id'],x['token_ids']) for x in spans]
        assert current[:len(prior)]==prior,'Previously retained Q/A text was removed or rewritten'
        all_text_spans=spans
        evicted+=len(receipt['evicted_media_units'])
        native=h['native_unit'];committed=native['committed_ids']
        assert committed and committed[-1]==controls['unit_end_token_id']
        assert h['is_listen']==native['native_is_listen'] and native['native_control_fields']['current_time']==index+1
        assert h['text']==native['complete_text']
        assert receipt['committed_ids']==committed and receipt['complete_generated_text']==native['complete_text']
        assert tokenizer.decode(committed,skip_special_tokens=True)==native['complete_text']
        assert not set(ids)&canonical_special_ids,'Released question contains control/media IDs'
        expected_qa_stream.extend(('question',index,t) for t in ids)
        expected_qa_stream.extend(('answer',index,t) for t in committed if t not in canonical_special_ids)
        actual_qa_stream=[(span['kind'],span['source_unit_id'],t) for span in spans for t in span['token_ids']]
        assert actual_qa_stream==expected_qa_stream,'Retained Q/A stream differs from actual question/generated token order'
        builder.add(h)
        if item['time_type']=='A' and not u['question_visible'] and not h['is_listen'] and h['text'].strip():pre_a.append(index)
        input_projection.append(dict(unit=u,source_image=frame['source_image'],fed_image=frame['fed_image'],text=text))
    assert question_unit is not None
    utterances=builder.finish()
    assert row['utterances']==utterances and row['emissions']==builder.emissions(utterances)
    assert row['utterance_audit']==builder.audit()
    assert row['pre_A_speaking_units']==pre_a
    assert row['GT_not_in_inference_input'] and not row['forced_listen'] and not row['forced_speak']
    return dict(verified=True,GT_not_in_inference_input=True,system_prompt=SYSTEM_PROMPT,context_max_units=CONTEXT_UNITS,
        context_previous_max_tokens=PREVIOUS_TEXT_LIMIT,text_history_policy=TEXT_HISTORY_POLICY,
        visual_fps=FPS,native_chunk_ms=CHUNK_MS,before_prefill_eviction_verified=True,
        visual_history_seconds=HISTORY_SECONDS,input_projection_sha256=digest(input_projection),
        units=len(history),evicted_units=evicted,emissions=row['emissions'],pre_A_emissions=pre_a,
        task_injected_once=True,question_token_ids=question_ids,question_source_unit_id=question_unit,
        all_question_and_response_text_retained=True,first_speak_utterance_audit_verified=True)

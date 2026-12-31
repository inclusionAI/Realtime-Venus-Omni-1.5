"""Run timed visual inference with the active Realtime-Venus-Omni-1.5 engine."""
import json
import os
import time

from interaction_protocol import *


def execute(engine,item):
    import torch
    from native_frames import SourceFrames
    from native_utterances import NativeUtterances
    reader=SourceFrames(item);history=[];latencies=[];failed=True
    try:
        engine.start(reader);controls=engine.controls();turns=NativeUtterances(engine.duplex.tokenizer,controls)
        for unit in item['units']:
            started=time.perf_counter()
            image,frame=reader.frame(unit)
            text=render_task(item,unit)
            before=bool(engine.duplex.current_turn_ended)
            with torch.inference_mode():
                result,native,forward,history_receipt=engine.execute_unit(unit,image,text)
                assert forward['success'] and forward['pending_logits_present']
                assert forward['native_mode']=='VISION'
                visible=forward['actual_text_input']
                before_generate=forward['current_turn_ended_before_generate']
            # Native current_time counts units; scoring timestamps use unit['end'] in source seconds.
            assert result['current_time']==unit['unit_index']+1
            raw_text=str(result.get('text') or '')
            assert not result['is_listen'] or not raw_text.strip()
            elapsed=time.perf_counter()-started;latencies.append(elapsed)
            h=dict(unit=unit,latency_s=elapsed,prefill=forward,actual_frame=frame,actual_text_input=visible,
                prefill_kwargs=dict(audio_waveform=None,frame_list_count=1,text_list=[text] if text is not None else None,max_slice_nums=1,batch_vision_feed=True),
                native_unit=native,text_history_receipt=history_receipt,text=raw_text,is_listen=result['is_listen'],
                current_turn_ended_before_prefill=before,current_turn_ended_before_generate=before_generate,
                current_turn_ended_after_generate=bool(engine.duplex.current_turn_ended),
                native_turn_end_positions=[i for i,t in enumerate(native['committed_ids']) if t in controls['turn_terminator_token_ids']])
            turns.add(h);history.append(h)
            if len(history)==1 or len(history)%16==0 or len(history)==len(item['units']):
                # Update the current-unit progress file during inference.
                progress=Path(os.environ['STREAMING_PRIORITY_WORKER_OUT'])/'PROGRESS.json'
                temporary=progress.with_name(progress.name+'.tmp.'+str(os.getpid()))
                temporary.write_text(json.dumps(dict(item_id=item['item_id'],unit_done=len(history),unit_total=len(item['units']),
                    role=os.environ['STREAMING_PRIORITY_ROLE'],run_name=os.environ['STREAMING_PRIORITY_RUN_NAME'],pid=os.getpid(),updated=time.time())))
                temporary.replace(progress)
        utterances=turns.finish()
        row=dict(item_id=item['item_id'],video_id=item['video_id'],item_index=item['item_index'],domain=item['domain'],
            inference_item_projection_sha256=digest(item),system_prompt_sha256=SYSTEM_SHA256,
            session_reset=engine.last_session_reset,native_control_token_ids=controls,history=history,
            utterances=utterances,utterance_audit=turns.audit(),emissions=turns.emissions(utterances),n_polls=len(history),poll_latencies=latencies,
            pre_A_speaking_units=[i for i,h in enumerate(history) if item['time_type']=='A' and not h['unit']['question_visible'] and not h['is_listen'] and h['text'].strip()],
            GT_not_in_inference_input=True,forced_listen=False,forced_speak=False,complete=True,protocol=PROTOCOL)
        row['memory_stats'] = engine.memory.stats()
        assert row['memory_stats']['scoring_chunks'] == row['n_polls'] - 1
        row['memory_stats']['native_visual_history'] = engine.memory.visual_count
        assert row['memory_stats']['native_visual_history'] <= 768
        validate_native_row(row,item,engine.duplex.tokenizer)
        failed=False
        return row
    finally:engine.end(abort=failed)

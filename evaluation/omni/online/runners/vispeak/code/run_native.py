"""Run native streaming inference on the six ViSpeak tasks."""
import math
import os
from pathlib import Path
import sys

BENCH = Path('__VENUS_BENCHMARK_ROOT__')
EVAL = BENCH/'codes/onestreamer/Eval'
VIS = EVAL/'Proactive_Eval/ViSpeak-Bench'
DATA = BENCH/'sources/vispeak'
FPS = 2
from venus_stream import checkpoint_manifest, load_engine, system_prompt
sys.path.insert(0, str(VIS/'src'))
from vispeak.prompts import ACTIVE_TASKS, build_online_task_prompt
from vispeak.scoring import response_is_in_time


def load_native():
    spec = dict(checkpoint_manifest(Path(os.environ['H'])), system_prompt=system_prompt())
    engine, _ = load_engine(spec)
    return engine(), spec['system_prompt']


def images(path, start, cutoff):
    """Choose the latest available frame at each absolute half-second block start."""
    import numpy as np
    from decord import VideoReader, cpu
    from PIL import Image
    from adapters.minicpmo45_av import aspect_preserving_area_size

    video = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    timestamps = video.get_frame_timestamp(np.arange(len(video)))
    starts = timestamps[:, 0] - timestamps[0, 0]
    duration = timestamps[-1, 1] - timestamps[0, 0]
    for tick in range(math.floor(start * FPS), math.floor(min(cutoff, duration) * FPS + 1e-8)):
        time = tick / FPS
        index = max(0, int(np.searchsorted(starts, time, side="right") - 1))
        image = Image.fromarray(video[index].asnumpy()).convert("RGB")
        yield time, image.resize(aspect_preserving_area_size(image.size,448), Image.Resampling.BICUBIC)


def predict(engine, system, task, row):
    user = build_online_task_prompt(task,row)
    target = row['conversations'][-1]
    ref = target.get('timespan',target.get('time'))
    end = float(ref[-1] if isinstance(ref,list) else ref) + 2.
    start = float(row.get('video_start_time',0))
    history, tokens = [], []
    visible_at = onset = None
    tokenizer = engine.duplex.tokenizer
    controls = engine.controls()
    closed = set(controls['turn_terminator_token_ids'])
    assert engine.protocol.FPS == FPS
    frames = images(DATA/row['video'], start, end)
    engine.start(None)
    try:
        assert engine.last_session_reset['system_prompt'] == system
        for i,(t,frame) in enumerate(frames):
            unit = dict(unit_index=i,start=t,end=t+1/FPS)
            result, native, _, _ = engine.execute_unit(unit,frame,user if i==0 else None)
            ids = native['committed_ids']
            speaking = not result['is_listen'] and result.get('action')!='delegate'
            history.append(dict(time=t+1/FPS,unit=i,speak=speaking,ids=ids,text=result['text'],user_injected=i==0))
            if speaking:
                if onset is None: onset=t+1/FPS
                tokens.extend(ids)
                if result['text'].strip() and visible_at is None: visible_at=t+1/FPS
            if closed.intersection(ids) or not speaking:
                if visible_at is not None: break
                tokens.clear()
                onset=None
    finally:
        frames.close()
        engine.end()
    prediction=tokenizer.decode(tokens,skip_special_tokens=True).strip() if visible_at is not None else None
    return dict(row,sample_id=row['video'],prediction=prediction,response_time=onset if prediction else None,
                time_correct=response_is_in_time(onset if prediction else None,ref),
                first_visible_time=visible_at,task_prompt=user,system_prompt=system,
                evaluation_mode='online_proactive',dialog_history=history)

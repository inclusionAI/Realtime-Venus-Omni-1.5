"""Evaluate the configured model on Omni-Life text."""

import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from venus_thinker import TRANSFORMERS_VERSION
from venus_stream import checkpoint_manifest, load_engine, system_prompt


BENCH = Path('__VENUS_BENCHMARK_ROOT__')
DEPENDENCIES = Path(__file__).resolve().parents[1] / 'dependencies'
sys.path.append(str(DEPENDENCIES))
from duplex_eval import run_queue as queue
from duplex_eval import omnilife_native_worker as capture_worker

ROLE = 'realtime_venus_omni_1_5'
NAME = '__VENUS_RUN_NAME_022__'
SHARED_MODEL = Path('__VENUS_MODEL__')
OUT = Path(os.getenv('VENUS_EVAL_RESULTS') or BENCH / 'results/OmniLife' / NAME)
if os.getenv("OMNILIFE_SMOKE_RUN") == "1":
    OUT = OUT / "pilot"
CATALOG = Path('__VENUS_OMNILIFE_CATALOG__')
RUBRIC = BENCH / 'sources/OmniLife/protocol/streaming-scoring.json'
TEMPLATE = DEPENDENCIES / 'streaming-system-cf65a7b1.txt'
DIGESTS = {
    CATALOG: '__VENUS_SHA256_093__',
    RUBRIC: '__VENUS_SHA256_079__',
    TEMPLATE: '__VENUS_SHA256_084__',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path):
    if digest(path) != DIGESTS[path]:
        raise ValueError(f'Unexpected input digest: {path}')


def read(path):
    return json.loads(path.read_bytes())


def worker_main():
    plan = read(OUT / 'PLAN.json')
    spec = plan['checkpoint_config']
    os.environ['HF_HOME'] = f"__VENUS_WORK_PATH_005__{NAME}_hf_{os.environ['CUDA_VISIBLE_DEVICES']}"

    def bind(args, gate):
        if (args.fps != 2 or args.mode != 'text' or args.audio_device != 'cpu'
                or gate['role'] != ROLE or not args.out_dir.resolve().is_relative_to(OUT.resolve())):
            raise ValueError('Unexpected OmniLife evaluation binding')
        expected = spec['checkpoint_sha256']
        current = checkpoint_manifest(spec['checkpoint'])['checkpoint_sha256']
        if gate['checkpoint_sha256'] != expected or current != expected:
            raise ValueError('Omni-Life checkpoint differs from the run plan')
        from transformers import AutoModel
        from unittest.mock import patch

        with patch.object(AutoModel._model_mapping, 'keys', return_value=()):
            engine_type, _ = load_engine(spec, sliding_window='off', allocator_fraction=0.36)
            engine = engine_type()
        import numpy as np
        import torch
        import transformers
        from venus_native_audio import attach_cpu_audio


        attach_cpu_audio(engine.model, torch)
        native = engine.duplex
        if (native.CHUNK_MS != 500 or native.FIRST_CHUNK_MS != 535 or native.force_listen_count != 0
                or native.decoder._window_config.sliding_window_mode != 'off'):
            raise ValueError('Unexpected OmniLife decoder cadence or KV policy')
        penalty = inspect.signature(native.streaming_generate).parameters['text_repetition_penalty'].default
        runtime = dict(engine.runtime, checkpoint=str(SHARED_MODEL),
                       chunk_ms=500, first_chunk_ms=535, audio_device='cpu',
                       sliding_window_mode='off', text_repetition_penalty=penalty,
                       force_listen_count=0, native_source=engine.source,
                       tokenizer=engine.tokenizer_receipt, profile_sha256=plan['profile_sha256'],
                       template_sha256=capture_worker.TEMPLATE_SHA256, transformers_version=transformers.__version__)
        def reset_audio_encoder_session(duplex):
            duplex.model.audio_past_key_values = None
            duplex.audio_buffer = np.empty(0, dtype=np.float32)
            duplex.audio_chunk_idx = 0

        provenance = SimpleNamespace(stamp_prediction=lambda row: dict(row, checkpoint_sha256=expected))
        return native, runtime, spec['system_prompt'], reset_audio_encoder_session, provenance, torch, np

    for flag, program in (('--ffmpeg', 'ffmpeg'), ('--ffprobe', 'ffprobe')):
        if not any(arg == flag or arg.startswith(flag + '=') for arg in sys.argv[1:]):
            sys.argv.extend((flag, os.getenv('VENUS_' + program.upper(), program)))
    capture_worker.run_worker(bind)


def selected_devices():
    smi = os.getenv('VENUS_DEVICE_SMI', 'nvidia-smi')
    raw = subprocess.check_output([smi, '--query-gpu=index,memory.total,memory.used',
                                   '--format=csv,noheader,nounits'], text=True, timeout=12)
    eligible = [str(index) for index, total, used in (map(int, row.split(',')) for row in raw.splitlines())
                if total - used >= 60 * 1024]
    selected = os.getenv('OMNILIFE_AUDIO_DEVICES', os.getenv('CUDA_VISIBLE_DEVICES'))
    cards = eligible[:8] if selected is None else [value.strip() for value in selected.split(',')]
    if not cards or len(cards) != len(set(cards)) or not set(cards).issubset(eligible):
        raise RuntimeError('Select distinct devices with at least 60 GiB free using OMNILIFE_AUDIO_DEVICES')
    return cards


def update(phase, **data):
    queue.write_json(OUT / 'STATUS.json', dict(phase=phase, updated_unix=time.time(), **data))


def score(smoke=False):
    predictions = OUT / ('smoke_captures.jsonl' if smoke else 'full_captures.jsonl')
    if not predictions.is_file():
        raise FileNotFoundError(f'Missing {predictions}. Run the corresponding inference first.')
    verify(RUBRIC)
    verify(CATALOG)
    rows = queue.read_jsonl(predictions)
    cases = read(RUBRIC)['cases']
    plan = read(OUT / 'PLAN.json')
    expected = cases.keys()
    smoke_ids = []
    if smoke:
        smoke_ids = [row['case_id'] for row in queue.smoke_rows(queue.read_jsonl(CATALOG), cases)]
        expected = set(smoke_ids)
    if (len(rows) != len(expected) or {row['case_id'] for row in rows} != expected
            or plan['input_mode'] != 'text'
            or Path(plan['checkpoint_config']['checkpoint']).resolve() != SHARED_MODEL.resolve()
            or any(row.get('capture_protocol') != capture_worker.PROTOCOL
                   or row.get('checkpoint_sha256') != plan['checkpoint_config']['checkpoint_sha256']
                   or row.get('input_mode') != plan['input_mode']
                   or row.get('capture_complete') is not True for row in rows)):
        raise ValueError(f'Expected {len(expected)} validated Omni-Life captures for this run')
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = queue.score_run(OUT, predictions, update,
                                 protocol=capture_worker.PROTOCOL, smoke_cases=smoke_ids)
        update(status)
        if status not in ('scored', 'scored_with_unobservable_eof'):
            raise RuntimeError(f'Omni-Life scoring is incomplete: {status}. See {OUT / "scoring_kimi_k3.log"}')
        result = OUT / 'scores_kimi_k3/streaming_summary.json'
        print(result, read(result)['main']['all'])


def launch(smoke_only=False):
    for path in (CATALOG, TEMPLATE, RUBRIC):
        verify(path)
    spec = dict(checkpoint_manifest(SHARED_MODEL), system_prompt=system_prompt())
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT.is_symlink():
        raise ValueError('Unexpected OmniLife output directory')

    predictions = OUT / 'full_captures.jsonl'
    if predictions.is_file() and not smoke_only:
        cards = read(OUT / 'PLAN.json')['cards']
    else:
        cards = selected_devices()
    if smoke_only:
        cards = cards[:1]

    plan = dict(cards=cards, fps=2, chunk_ms=500, first_chunk_ms=535,
                input_mode='text', cases=400, audio_device='cpu', sliding_window_mode='off',
                audio_encoder='native_streaming_whisper_kv',
                transformers_version=TRANSFORMERS_VERSION, capture_protocol=capture_worker.PROTOCOL,
                profile_sha256=hashlib.sha256(spec['system_prompt'].encode()).hexdigest(),
                worker_sha256=digest(Path(__file__)), checkpoint_config=spec,
                omni_template_sha256=DIGESTS[TEMPLATE])
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = OUT / 'PLAN.json'
        if binding.exists() and (previous := read(binding)) != plan:
            dependency_change = {key: plan[key] for key in ('worker_sha256', 'transformers_version')}
            if (dict(previous, **dependency_change) != plan
                    or any(OUT.glob('*/shard_*/cases/*.json'))):
                raise ValueError('Existing outputs use different settings. Configure a new Omni-Life run name.')
        queue.write_json(binding, plan)
        queue.RUNTIME = Path(sys.executable)
        queue.CODE = Path(__file__).resolve().parent
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', INTERACTION_FPS='2',
                   PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                   USE_TF='0', USE_FLAX='0',
                   DISABLE_ADDMM_CUDA_LT='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        cases = read(RUBRIC)['cases']
        rows = queue.read_jsonl(CATALOG)
        if len(rows) != 400 or {r['case_id'] for r in rows} != cases.keys():
            raise ValueError('Expected the original OmniLife 400-scene text set')
        predictions = OUT / 'full_captures.jsonl'
        if smoke_only or not predictions.is_file():
            with tempfile.TemporaryDirectory(prefix='omnilife_gate_') as work:
                root = Path(work)
                ready = root / 'ready.json'
                queue.write_json(ready, dict(role=ROLE, checkpoint_sha256=spec['checkpoint_sha256']))
                smoke = queue.smoke_rows(rows, cases)
                smoke_catalog = root / 'smoke.jsonl'
                queue.write_jsonl(smoke_catalog, smoke)
                queue.infer(OUT, ready, smoke_catalog, smoke, 'text', 2, cards[:1], 'smoke', 'cpu', env, update)
                if smoke_only:
                    update('smoke_complete', mode='text')
                    return
                queue.infer(OUT, ready, CATALOG, rows, 'text', 2, cards, 'full', 'cpu', env, update)
        template = TEMPLATE.read_text()
        by_case = {r['case_id']: r for r in rows}
        captures = queue.read_jsonl(predictions)
        if len(captures) != 400 or {r['case_id'] for r in captures} != by_case.keys():
            raise ValueError('Incomplete Realtime-Venus-Omni-1.5 text predictions')
        for row in captures:
            task = by_case[row['case_id']]['task']
            system = spec['system_prompt'] + '\n\n' + template.replace('{{USER_REQUEST}}', task)
            if row['system_prompt_sha256'] != hashlib.sha256(system.encode()).hexdigest():
                raise ValueError(f"Unexpected system prompt for {row['case_id']}")
        assert len(queue.read_jsonl(predictions))==400
        update('inference_complete',fps=2,mode='text')

if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['smoke']:
        os.environ['OMNILIFE_SMOKE_RUN'] = '1'
        OUT = OUT / 'pilot'
        launch(smoke_only=True)
    elif sys.argv[1:] == ['launch']:
        launch()
    elif sys.argv[1:] == ['score', '--smoke']:
        OUT = OUT / 'pilot'
        score(smoke=True)
    elif sys.argv[1:] == ['score']:
        score()
    else:
        worker_main()

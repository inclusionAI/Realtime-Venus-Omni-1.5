"""Evaluate the configured checkpoint with the InteractionBench visual memory protocol."""

import argparse
import fcntl
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import time
import sys

import venus_kimi
from interaction_smoke import smoke_ids
from venus_merged import init_merged_duplex, load_merged_checkpoint, merged_manifest


BENCH = Path('__VENUS_BENCHMARK_ROOT__')
ROLE = '__VENUS_MEMORY_INTERACTION_ROLE__'
NAME = 'interactionbench_memory_6s6s'
PROFILE = Path(__file__).resolve().parents[1] / 'REFERENCE_RUN_CONFIG.json'
MEMORY_RUNNER = Path(__file__).resolve().parent / 'runner'
LISTEN_KEEP_POSITIONS = ()
MEMORY_BUDGET = {'live_seconds': 6, 'live_chunks': 12, 'live_visual': 768, 'history_visual': 768, 'level1_chunks': 48, 'level1_visual': 384, 'level2_visual': 384, 'level1_structure_chunks': 12, 'level2_structure_chunks': 0, 'total_structure_chunks': 24, 'score_every_chunks': 1, 'history_listen': 'fifo_with_unit', 'history_speak': 'fifo_with_unit', 'history_chunk_structure': 'fifo_with_unit', 'decay_scope': 'off', 'retain_question_and_answer_text': True, 'answer_kv_policy': 'keep_with_chunk_then_archive_on_structure_eviction'}
RESULT = Path(__file__).resolve().parents[1]
CATALOG = Path('__VENUS_MEMORY_INTERACTION_CATALOG__')
MODEL = Path('__VENUS_MODEL__')
FFMPEG = os.getenv('VENUS_FFMPEG', 'ffmpeg')
TOKENS = ('<delegate>', '</delegate>', '<backend>', '</backend>', '<|interrupt|>')
CARDS = tuple(int(card) for card in os.getenv('INTERACTION_MEMORY_CARDS', '0,1,2,3,4,5,6,7').split(','))
LOGS = RESULT / 'logs'
COMMAND = [sys.executable, '-Bu', str(Path(__file__).resolve())]


def read(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def manifest():
    profile = read(PROFILE)
    if profile['memory_budget'] != MEMORY_BUDGET or profile['context_units'] != 24:
        raise ValueError('Expected the current 6+6 memory profile')
    return dict(role=ROLE, input_catalog_sha256=hash_file(CATALOG),
                prompt_source=str(PROFILE), prompt_source_sha256=hash_file(PROFILE),
                system_prompt=profile['system_prompt'], **merged_manifest(MODEL),
                cards=list(CARDS), fps=2, chunk_ms=500, first_chunk_ms=535,
                window_s=12, context_units=24, keep_all_qa_text=True, judge=f'{venus_kimi.MODEL}/v2',
                memory_budget=MEMORY_BUDGET,
                memory_code_sha256={p.name: hash_file(p) for p in sorted(MEMORY_RUNNER.glob('*.py'))},
                code_sha256=hash_file(Path(__file__).resolve()))


def load_runtime(spec):
    import torch
    import transformers
    if torch.cuda.device_count() != 1 or transformers.__version__ != '4.57.1':
        raise RuntimeError('Expected one visible inference device')
    torch.cuda.set_device(0)
    if fraction := os.environ.get('INTERACTION_SHARED_ALLOCATOR_LIMIT'):
        torch.cuda.set_per_process_memory_fraction(float(fraction), 0)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    sys.path.insert(0, str(MEMORY_RUNNER / 'runtime'))
    from venus_cache import install_cache_compatibility
    install_cache_compatibility()

    if any(hash_file(MEMORY_RUNNER / name) != digest for name,digest in spec['memory_code_sha256'].items()):
        raise ValueError('Memory implementation changed after the run was staged')
    if 'interaction_protocol' in sys.modules:
        raise ValueError('Memory protocol must be loaded first')
    sys.path.insert(0, str(MEMORY_RUNNER))
    import interaction_protocol as protocol
    assert (protocol.FPS,protocol.CHUNK_MS,protocol.FIRST_CHUNK_MS,protocol.CONTEXT_UNITS)==(2,500,535,24)
    protocol.SYSTEM_PROMPT = spec['system_prompt']
    protocol.SYSTEM_SHA256 = hashlib.sha256(protocol.SYSTEM_PROMPT.encode()).hexdigest()
    # Use the same frame sampler with the verified shared FFmpeg binary.
    frame_spec = importlib.util.spec_from_file_location('native_frames', RESULT / 'code/native_frames.py')
    frames = importlib.util.module_from_spec(frame_spec)
    sys.modules['native_frames'] = frames
    frame_spec.loader.exec_module(frames)
    from run_interaction_native_worker import execute
    from structure_history import StructureWindow
    from turn_eos import enable_turn_eos_chunk_close
    from venus_interaction import NativeInteractionEngine

    class CheckpointEngine(NativeInteractionEngine):
        def __init__(self):
            super().__init__(protocol, StructureWindow, visual_history_seconds=6)
            checkpoint = Path(spec['checkpoint'])
            merged = load_merged_checkpoint(checkpoint, with_talker=False)
            self.model = merged.thinker.cuda()
            self.model.config.audio_chunk_length = 0.5
            self.runtime = dict(checkpoint=str(checkpoint), checkpoint_format=spec['checkpoint_format'])
            self.duplex = init_merged_duplex(
                merged, generate_audio=False, sliding_window_mode='context',
                chunk_ms=protocol.CHUNK_MS, first_chunk_ms=protocol.FIRST_CHUNK_MS,
                context_max_units=protocol.CONTEXT_UNITS,
                context_previous_max_tokens=protocol.PREVIOUS_TEXT_LIMIT, force_listen_count=0)
            self.duplex.turn_terminator_token_ids = [self.duplex.turn_eos_token_id]
            assert (self.duplex.CHUNK_MS,self.duplex.FIRST_CHUNK_MS)==(500,535)
            original = inspect.unwrap(self.duplex.streaming_prefill)
            source_path = Path(inspect.getsourcefile(original))
            if not source_path.is_file() or hash_file(source_path) != spec['checkpoint_files']['modeling_thinker.py']:
                raise ValueError('The loaded native code differs from the chosen checkpoint')
            enable_turn_eos_chunk_close(self.duplex)
            tokenizer = self.duplex.tokenizer
            registered = read(checkpoint / 'added_tokens.json')
            token_ids = {token: tokenizer.convert_tokens_to_ids(token) for token in TOKENS}
            embedding_count = self.model.llm.get_input_embeddings().num_embeddings
            if any(token_ids[token] != registered[token] or not 0 <= token_ids[token] < embedding_count
                   for token in TOKENS):
                raise ValueError('Extended tokenizer IDs do not match checkpoint embedding rows')
            self.training = dict(prompt_source=str(PROFILE), template_sha256=protocol.SYSTEM_SHA256)
            self.source = dict(checkpoint_native_source=str(source_path), mixed_input_fix=True,
                               turn_eos_chunk_close=True)
            self.tokenizer_receipt = dict(extended_token_ids=token_ids,
                                          tokenizer_config_sha256=spec['checkpoint_files']['tokenizer_config.json'])

        def execute_unit(self, unit, image, text):
            result, native, prefill, receipt = super().execute_unit(unit, image, text)
            native['native_generator_unmodified'] = False
            return result, native, prefill, receipt

    catalog = read(CATALOG)
    catalog.update(system_prompt=protocol.SYSTEM_PROMPT, system_prompt_sha256=protocol.SYSTEM_SHA256,
                   protocol=protocol.PROTOCOL, context_max_units=protocol.CONTEXT_UNITS,
                   visual_history_s=protocol.HISTORY_SECONDS, text_history_policy=protocol.TEXT_HISTORY_POLICY)
    protocol.validate_catalog(catalog)
    return CheckpointEngine, execute, protocol, catalog


def verify_attached_smoke(row):
    maximum = 0
    for step in row['history']:
        receipt = step['text_history_receipt']
        uid = receipt['unit_index']
        for span in receipt['attached_answer_spans']:
            assert 12 <= uid - span['source_unit_id'] < 24
        for span in receipt['after']['archived_text_spans']:
            if span['kind'] == 'answer':
                assert uid - span['source_unit_id'] >= 24
        maximum = max(maximum, receipt['after']['history_attached_answer_tokens'])
    return maximum


def worker(lane, smoke, limit=None):
    spec = read(RESULT / 'RUN_CONFIG.json')
    engine_type, execute, protocol, catalog = load_runtime(spec)
    # Only the full-run pilot can create the mandatory archival receipt under smoke/.
    smoke_folder = 'smoke_subset' if limit is not None else 'smoke'
    out = RESULT / (smoke_folder if smoke else f'shard_{lane:02d}')
    out.mkdir(exist_ok=True)
    os.environ.update(STREAMING_PRIORITY_WORKER_OUT=str(out), STREAMING_PRIORITY_ROLE=ROLE,
                      STREAMING_PRIORITY_RUN_NAME=NAME)
    assignment = {item['item_id']: item for item in catalog['items']}
    long_id = None
    extended = smoke and limit in (None, 4)
    if smoke:
        ids = smoke_ids(catalog['items'], limit or 4)
        if extended:
            long_id = os.getenv('INTERACTION_MEMORY_SMOKE_ITEM')
            if not long_id:
                long_id = max(catalog['items'], key=lambda item: len(item['units']))['item_id']
            ids = list(dict.fromkeys([*ids, long_id]))
    else:
        ids = read(RESULT / 'SHARDS.json')[lane]
    engine = engine_type()
    print('MODEL_READY', out.name, engine.tokenizer_receipt, flush=True)
    smoke_evidence = dict(listen_seen=0, listen_removed=0, retained_listen=0, attached_answers=0, archived_answers=0)
    for item_id in ids:
        path = out / protocol.safe_id(item_id)
        if path.exists() and read(path)['item_id'] == item_id:
            if smoke:
                row = read(path)
                audit = row['memory_stats']
                smoke_evidence['listen_seen'] += audit['history_listen_seen']
                smoke_evidence['listen_removed'] += audit['history_listen_removed']
                smoke_evidence['retained_listen'] += audit['retained_history_listen']
                smoke_evidence['attached_answers'] += verify_attached_smoke(row)
                smoke_evidence['archived_answers'] += audit['archived_history_answer_tokens']
            continue
        try:
            row = execute(engine, assignment[item_id])
        except RuntimeError as error:
            if smoke or str(error) not in ('Native listen unit contained spoken text tokens',
                                           'A native listen unit contains visible text'):
                raise
            skipped = RESULT / 'skipped_cases'
            skipped.mkdir(exist_ok=True)
            write(skipped / protocol.safe_id(item_id), dict(item_id=item_id, error=str(error)))
            print('ITEM_SKIPPED', item_id, str(error), flush=True)
            continue
        row.update(role=ROLE, run_name=NAME, model=ROLE, run=NAME)
        audit = row['memory_stats']
        assert audit['scoring_chunks'] == row['n_polls'] - 1 and audit['decayed_prefills'] == 0
        if smoke and item_id == long_id:
            assert audit['level2_prunes'] > 0
            history_peak = max(unit['text_history_receipt']['after']['visual_history_tokens']
                               for unit in row['history'])
            assert history_peak == 768
            smoke_evidence['history_visual_peak'] = history_peak
            smoke_evidence['history_visual_at_end'] = audit['native_visual_history']
        assert audit['history_listen_removed'] + audit['retained_history_listen'] == audit['history_listen_seen']
        assert audit['l2_chunks'] == 0
        assert audit['archived_history_answer_tokens'] == audit['archived_answer_tokens_on_structure_drop']
        assert audit['generated_answer_tokens'] == sum(
            audit[k] for k in ('live_answer_tokens', 'attached_history_answer_tokens',
                               'archived_history_answer_tokens'))
        assert 0 <= audit['l1_chunks'] <= 12
        if smoke and item_id == long_id:
            assert audit['l1_chunks'] == 12 and audit['structure_tokens'] > 0
            recent_max = max(len(unit['text_history_receipt']['active_media_unit_ids'])
                             for unit in row['history'])
            assert recent_max == 12
            smoke_evidence['live_chunks'] = recent_max
            smoke_evidence['history_structure_chunks'] = audit['l1_chunks']
        if smoke:
            smoke_evidence['listen_seen'] += audit['history_listen_seen']
            smoke_evidence['listen_removed'] += audit['history_listen_removed']
            smoke_evidence['retained_listen'] += audit['retained_history_listen']
            smoke_evidence['attached_answers'] += verify_attached_smoke(row)
            smoke_evidence['archived_answers'] += audit['archived_history_answer_tokens']
            print('MEMORY_SMOKE', item_id, audit, flush=True)
        # Detailed history and turn traces belong in smoke predictions.
        if not smoke:
            del row['history'], row['utterance_audit'], row['utterances']
        write(path, row)
        print('ITEM_DONE', item_id, row['n_polls'], len(row['emissions']), flush=True)
    if extended:
        if not smoke_evidence['listen_seen'] or not smoke_evidence['retained_listen']:
            raise RuntimeError(f'Smoke did not exercise action retirement and answer archival: {smoke_evidence}')
        if not (smoke_evidence['attached_answers'] and smoke_evidence['archived_answers']):
            raise RuntimeError(f'Smoke did not exercise both attachment and archival: {smoke_evidence}')
        write(out / 'HISTORY_ACTIONS_VERIFIED.json', smoke_evidence)
    receipt = dict(items=len(ids), native_protocol=protocol.PROTOCOL)
    if smoke:
        receipt.update(item_ids=ids, checkpoint_sha256=spec['checkpoint_sha256'])
    write(out / 'COMPLETE.json', receipt)


def free_cards():
    smi = os.getenv('VENUS_DEVICE_SMI', 'nvidia-smi')
    rows = subprocess.check_output([smi, '--query-gpu=index,memory.used',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15).splitlines()
    return [i for i, used in (map(int, row.split(',')) for row in rows) if i in CARDS and used <= 512]


def start(lane, action, card, limit=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), INTERACTION_FPS='2',
               DISABLE_ADDMM_CUDA_LT='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
               HF_HOME=str(Path('__VENUS_MEMORY_WORK_PATH_002__') / f'hf_{lane}'),
               INTERACTION_NATIVE_FRAME_CACHE='__VENUS_MEMORY_WORK_PATH_003__')
    with (LOGS / f'{action}_{lane:02d}.log').open('a') as stream:
        cmd = [*COMMAND, action, '--lane', str(lane)]
        if limit is not None:
            cmd += ['--limit', str(limit)]
        return subprocess.Popen(cmd, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)


def launch(*, smoke_only=False, limit=2):
    spec = manifest()
    prior = RESULT / 'RUN_CONFIG.json'
    if prior.exists() and read(prior) != spec:
        raise RuntimeError('A different configuration already owns this result directory')
    write(prior, spec)
    catalog = {row['item_id']: row for row in read(CATALOG)['items']}
    if len(catalog) != 1060:
        raise ValueError('Expected the full 1,060-item benchmark')
    counts = [0] * len(CARDS)
    shards = [[] for _ in CARDS]
    for item in sorted(catalog.values(), key=lambda row: (-len(row['units']), row['item_id'])):
        lane = min(range(len(CARDS)), key=counts.__getitem__)
        shards[lane].append(item['item_id'])
        counts[lane] += len(item['units'])
    for shard in shards:
        shard.sort(key=lambda item_id: len(catalog[item_id]['units']))
    assert sum(map(len, shards)) == len(catalog)
    write(RESULT / 'SHARDS.json', shards)
    if not shutil.which(FFMPEG):
        raise ValueError('FFmpeg executable was not found')
    LOGS.mkdir(exist_ok=True)
    if smoke_only:
        if not (cards := free_cards()):
            raise RuntimeError('No idle card available for smoke')
        if start(0, 'smoke', cards[0], limit=limit).wait():
            raise RuntimeError(f'Smoke failed. See {LOGS}')
        print('SMOKE_COMPLETE', flush=True)
        return
    if not (RESULT / 'smoke/COMPLETE.json').is_file():
        while not (cards := free_cards()):
            time.sleep(10)
        print('SMOKE_STARTED', cards[0], flush=True)
        if start(0, 'smoke', cards[0]).wait():
            raise RuntimeError('Smoke failed')
    if not (RESULT / 'smoke/HISTORY_ACTIONS_VERIFIED.json').is_file():
        raise RuntimeError('The smoke must verify the configured LISTEN retention ratio before launch')
    pending = [lane for lane in range(len(CARDS)) if not (RESULT / f'shard_{lane:02d}/COMPLETE.json').exists()]
    active, outcomes, attempts = {}, {}, {}
    while pending or active:
        for lane, (card, proc) in list(active.items()):
            if proc.poll() is not None:
                outcomes[lane] = proc.returncode
                del active[lane]
                if proc.returncode and attempts[lane] < 2:
                    pending.append(lane)
        busy = {card for card, proc in active.values()}
        cards = [card for card in free_cards() if card not in busy] if pending else []
        for lane, card in zip(pending, cards):
            active[lane] = card, start(lane, 'worker', card)
            attempts[lane] = attempts.get(lane, 0) + 1
            print('WORKER_STARTED', lane, card, active[lane][1].pid, flush=True)
        del pending[:len(cards)]
        write(RESULT / 'WORKERS.json', dict(
            active={str(lane): dict(card=card,pid=proc.pid) for lane,(card,proc) in active.items()},
            pending=pending, outcomes=outcomes))
        if pending or active:
            time.sleep(12)
    if any(outcomes.values()):
        raise RuntimeError(f'Workers failed: {outcomes}')
    predicted = {read(p)['item_id'] for p in RESULT.glob('shard_*/*.json') if len(p.stem) == 64}
    skipped = {read(p)['item_id'] for p in (RESULT / 'skipped_cases').glob('*.json')} - predicted
    if predicted | skipped != {item for lane in shards for item in lane}:
        raise RuntimeError(f'Incomplete inference: {len(predicted)}/{len(catalog)}, skipped={len(skipped)}')
    if skipped:
        write(RESULT / 'INFERENCE_PARTIAL.json', dict(items=len(predicted), role=ROLE, skipped=sorted(skipped)))
        print('INFERENCE_PARTIAL', len(skipped), flush=True)
    else:
        write(RESULT / 'INFERENCE_COMPLETE.json', dict(items=len(predicted), role=ROLE))
        print('INFERENCE_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch', 'pilot', 'smoke', 'worker'))
    parser.add_argument('--lane', type=int, choices=range(len(CARDS)), default=0)
    parser.add_argument('--limit', type=int, choices=(1, 2, 4),
                        help='Smoke items (default 2, use 4 for A/B/C plus archival checks)')
    args = parser.parse_args()
    if args.limit is not None and args.mode not in ('pilot', 'smoke'):
        parser.error('Use --limit only for smoke inference')
    if Path(__file__).resolve() != RESULT / 'code/run.py':
        raise ValueError('Run from the registered result directory')
    os.umask(0o077)
    if args.mode in ('launch', 'pilot'):
        with (RESULT / 'controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(smoke_only=args.mode == 'pilot', limit=args.limit or 2)
    elif args.mode == 'smoke':
        worker(args.lane, True, limit=args.limit)
    else:
        with (RESULT / f'worker_{args.lane:02d}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (RESULT / f'shard_{args.lane:02d}/COMPLETE.json').exists():
                worker(args.lane, False)


if __name__ == '__main__':
    main()

"""Evaluate the configured checkpoint with the InteractionBench FIFO protocol."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time

import venus_kimi
from interaction_smoke import score_smoke, smoke_ids
from venus_stream import PROMPT_FILE, RUNNER, checkpoint_manifest, hash_file, load_engine, read, system_prompt


BENCH = Path('__VENUS_BENCHMARK_ROOT__')
FAMILY = 'interaction_duplex_w8s_2fps_taskonce_qahistory_firstspeak_no_task_hint_20261201'
ROLE = '__VENUS_RUN_NAME_002__'
NAME = FAMILY + '_' + ROLE
RESULT = Path(os.getenv('VENUS_EVAL_RESULTS') or BENCH / 'results/interactionbench' / NAME)
if os.getenv('INTERACTION_SMOKE_RUN') == '1':
    RESULT = RESULT / 'smoke'
CATALOG = Path('__VENUS_INTERACTION_CATALOG__')
MODEL = Path('__VENUS_MODEL__')
FFMPEG = os.getenv('VENUS_FFMPEG', 'ffmpeg')
TOKENS = ('<delegate>', '</delegate>', '<backend>', '</backend>', '<|interrupt|>')
LOGS = RESULT / 'logs'
COMMAND = [sys.executable, '-Bu', str(Path(__file__).resolve())]


def write(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def manifest(cards):
    return dict(role=ROLE, input_catalog_sha256=hash_file(CATALOG),
                prompt_source_sha256=hash_file(PROMPT_FILE), system_prompt=system_prompt(),
                **checkpoint_manifest(MODEL), cards=cards, fps=2, chunk_ms=500,
                first_chunk_ms=535, window_s=8, context_units=16,
                keep_all_qa_text=True, judge=f'{venus_kimi.MODEL}/v2',
                code_sha256=hash_file(Path(__file__).resolve()))


def load_runtime(spec):
    engine, protocol = load_engine(spec, allocator_fraction=os.getenv('INTERACTION_ALLOCATOR_FRACTION'))
    from run_interaction_native_worker import execute
    if hash_file(CATALOG) != spec['input_catalog_sha256']:
        raise ValueError('The input catalog changed after staging')
    catalog = read(CATALOG)
    catalog.update(system_prompt=protocol.SYSTEM_PROMPT, system_prompt_sha256=protocol.SYSTEM_SHA256)
    protocol.validate_catalog(catalog)
    return engine, execute, protocol, catalog


def worker(lane, smoke):
    spec = read(RESULT / 'RUN_CONFIG.json')
    engine_type, execute, protocol, catalog = load_runtime(spec)
    smoke_dir = 'smoke_' + os.environ.get('INTERACTION_NODE', 'local')
    out = RESULT / (smoke_dir if smoke else f'shard_{lane:02d}')
    out.mkdir(exist_ok=True)
    os.environ.update(STREAMING_PRIORITY_WORKER_OUT=str(out), STREAMING_PRIORITY_ROLE=ROLE,
                      STREAMING_PRIORITY_RUN_NAME=NAME)
    assignment = {item['item_id']: item for item in catalog['items']}
    if smoke:
        ids = smoke_ids(catalog['items'], spec['smoke_limit'])
    else:
        ids = read(RESULT / 'SHARDS.json')[lane]
    engine = engine_type()
    print('MODEL_READY', out.name, engine.tokenizer_receipt, flush=True)
    for item_id in ids:
        path = out / protocol.safe_id(item_id)
        if path.exists() and read(path)['item_id'] == item_id:
            continue
        row = execute(engine, assignment[item_id])
        row.update(role=ROLE, run_name=NAME, model=ROLE, run=NAME)
        # Detailed history and turn traces belong in smoke predictions.
        if not smoke:
            del row['history'], row['utterance_audit'], row['utterances']
        write(path, row)
        print('ITEM_DONE', item_id, row['n_polls'], len(row['emissions']), flush=True)
    receipt = dict(items=len(ids), native_protocol=protocol.PROTOCOL)
    if smoke:
        receipt.update(item_ids=ids, checkpoint_sha256=spec['checkpoint_sha256'])
    write(out / 'COMPLETE.json', receipt)


def score(smoke=False):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    official = runpy.run_path(str(RUNNER / 'scoring/score_ready.py'))
    if smoke:
        return score_smoke(official, RESULT, RESULT / 'smoke_local', CATALOG, MODEL, ROLE)
    _, items, evaluation, judgebase, judgeapi = official['sources']()
    predictions = RESULT / 'preds.jsonl'
    data = []
    for path in sorted(RESULT.glob('shard_*/*.json')):
        if path.name in ('PROGRESS.json', 'COMPLETE.json'):
            continue
        value = read(path)
        if value['model'] != ROLE or value['complete'] is not True:
            raise ValueError('Unverified prediction')
        data.append(value)
    if len(data) != len(items) or {row['item_id'] for row in data} != items.keys():
        raise ValueError('Expected the full InteractionBench split')
    predictions.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in data))
    work = RESULT / 'cpu_scoring'
    work.mkdir(exist_ok=True)
    judge = official['make_judge'](judgeapi, judgebase, work)
    cfg = evaluation.EvalConfig(
        predictions=str(predictions), data=str(official['DATA']),
        mcq_key=str(official['DATA'] / 'mcq/mcq_key_v4.jsonl'), items=None, skip_missing=False,
        judge=judge.name, judge_cache=str(judge.cache_path), judge_prompt='v2',
        delta=5., pre_tol=1., use_gate=False)
    summary, records = evaluation.evaluate(cfg, judge=judge)
    if len(records) != 1060 or {row['item_id'] for row in records} != items.keys():
        raise RuntimeError('Scoring did not cover the complete split')
    evaluation.write_outputs(RESULT / 'scores', summary, records)
    write(RESULT / 'SCORE_COMPLETE.json', summary['overall'])


def start(lane, action, card, node):
    fraction = os.getenv("INTERACTION_ALLOCATOR_FRACTION", "0.90")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), INTERACTION_ALLOCATOR_FRACTION=fraction, INTERACTION_NODE=node, INTERACTION_FPS='2',
               DISABLE_ADDMM_CUDA_LT='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
               HF_HOME=str(Path('__VENUS_WORK_PATH_005__') / ROLE / f'inter_hf_{lane}'),
               INTERACTION_NATIVE_FRAME_CACHE='__VENUS_WORK_PATH_006__')
    with (LOGS / f'{node}_{action}_{lane:02d}.log').open('a') as stream:
        return subprocess.Popen([*COMMAND, action, '--lane', str(lane)], env=env,
                                stdout=stream, stderr=subprocess.STDOUT)


def selected_devices():
    selected = os.getenv('INTERACTION_DEVICES', os.getenv('CUDA_VISIBLE_DEVICES'))
    if selected is None:
        listing = subprocess.check_output([
            os.getenv('VENUS_DEVICE_SMI', 'nvidia-smi'),
            '--query-gpu=index,memory.used', '--format=csv,noheader,nounits',
        ], text=True, timeout=15)
        cards = [index.strip() for index, used in (row.split(',') for row in listing.splitlines())
                 if int(used) < 512]
    else:
        cards = [value.strip() for value in selected.split(',') if value.strip()]
    if not cards or len(cards) != len(set(cards)):
        raise ValueError('Select distinct devices with INTERACTION_DEVICES or CUDA_VISIBLE_DEVICES')
    return cards


def launch(smoke=False, limit=2):
    cards = selected_devices()
    if smoke:
        cards = cards[:1]
    if not shutil.which(FFMPEG):
        raise ValueError('FFmpeg executable was not found')
    spec = manifest(cards)
    if smoke:
        spec['smoke_limit'] = limit
    prior = RESULT / 'RUN_CONFIG.json'
    if prior.exists() and read(prior) != spec:
        raise RuntimeError('A different configuration already owns this result directory')
    write(prior, spec)
    sizes = [0] * len(cards)
    shards = [[] for _ in cards]
    for item in sorted(read(CATALOG)['items'], key=lambda row: -len(row['units'])):
        lane = min(range(len(cards)), key=sizes.__getitem__)
        shards[lane].append(item['item_id'])
        sizes[lane] += len(item['units'])
    ids = [item for shard in shards for item in shard]
    if len(ids) != 1060 or len(set(ids)) != 1060:
        raise ValueError('Expected 1,060 distinct items in the InteractionBench catalog')
    write(RESULT / 'SHARDS.json', shards)
    LOGS.mkdir(exist_ok=True)
    action = 'smoke-worker' if smoke else 'worker'
    children = []
    try:
        for lane, card in enumerate(cards):
            child = start(lane, action, card, 'local')
            children.append((lane, child))
            print('STARTED', lane, card, child.pid, flush=True)
        while True:
            running = False
            for lane, child in children:
                status = child.poll()
                if status is None:
                    running = True
                elif status:
                    raise RuntimeError(f'InteractionBench worker {lane} exited {status}. See {LOGS}')
            if not running:
                break
            time.sleep(1)
        for lane, _ in children:
            output = RESULT / ('smoke_local' if smoke else f'shard_{lane:02d}')
            receipt = read(output / 'COMPLETE.json')
            if receipt['items'] != (limit if smoke else len(shards[lane])):
                raise ValueError(f'Incomplete InteractionBench worker {lane}')
    finally:
        for _, child in children:
            if child.poll() is None:
                child.terminate()
        for _, child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('launch', 'smoke', 'worker', 'smoke-worker', 'score'))
    parser.add_argument('--lane', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='Score only the completed smoke run')
    parser.add_argument('--limit', type=int, choices=(1, 2, 3), help='Smoke items (default 2, use 3 for A/B/C)')
    args = parser.parse_args()
    if args.smoke and args.mode != 'score' or args.limit is not None and args.mode != 'smoke':
        parser.error('Use --smoke with score and --limit with smoke')
    os.umask(0o077)
    if args.mode == 'smoke' or args.smoke:
        global RESULT, LOGS
        RESULT = RESULT / 'smoke'
        LOGS = RESULT / 'logs'
        os.environ['INTERACTION_SMOKE_RUN'] = '1'
    if args.mode in ('launch', 'smoke', 'score'):
        RESULT.mkdir(parents=True, exist_ok=True)
        with (RESULT / 'controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == 'score':
                score(smoke=args.smoke)
            else:
                launch(smoke=args.mode == 'smoke', limit=args.limit or 2)
    else:
        worker(args.lane, args.mode == 'smoke-worker')


if __name__ == '__main__':
    main()

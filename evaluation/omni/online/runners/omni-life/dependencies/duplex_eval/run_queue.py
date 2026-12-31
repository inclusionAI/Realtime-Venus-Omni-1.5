"""Dispatch and collect shards for the current Omni-Life profile."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import venus_kimi
else:
    import venus_kimi


CODE = Path(__file__).resolve().parent
RUNTIME = Path(sys.executable)
SCENES = 400
JUDGE_SCHEMA = 'omnilife-r34-moonshot-v3'


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_atomic(path, text):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def write_json(path, value):
    write_atomic(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    write_atomic(path, ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def aggregate(paths, expected, destination):
    by_case = {}
    for path in paths:
        receipt = read_json(path.parent / 'COMPLETE.json')
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == receipt['capture_sha256'], path
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        assert len(rows) == receipt['capture_count'], path
        for row in rows:
            case = row['case_id']
            assert case not in by_case, ('duplicate capture', case)
            assert row['capture_complete'] is True, ('incomplete capture', case)
            by_case[case] = row
    wanted = [row['case_id'] for row in expected]
    assert len(wanted) == len(set(wanted)) and set(wanted) == set(by_case), 'OmniLife coverage mismatch'
    write_jsonl(destination, [by_case[case] for case in wanted])


def smoke_rows(rows, cases):
    """Choose the same two scenes for inference and scoring."""
    if len(rows) != SCENES or {row["case_id"] for row in rows} != cases.keys():
        raise ValueError("Incomplete Omni-Life catalog")
    def quiet(row):
        case = cases[row["case_id"]]
        return not (case["required_events"] or case.get("terminal_count"))
    return [min((row for row in rows if row["media_end_s"] >= 12 and quiet(row) == silent),
                key=lambda row: row["media_end_s"]) for silent in (True, False)]


def scoring_status(summary, protocol, captures_digest, *, smoke=False):
    if (summary.get("judge_requested") != venus_kimi.MODEL
            or summary.get("judge_receipt_schema") != JUDGE_SCHEMA
            or summary.get("judge_temperature") != venus_kimi.TEMPERATURE
            or summary.get("judge_endpoint") != venus_kimi.ENDPOINT
            or summary.get("capture_protocol") != protocol
            or summary.get("predictions_sha256") != captures_digest):
        return None
    count = 2 if smoke else SCENES
    if summary.get("scope", "full") != ("smoke" if smoke else "full"):
        return None
    if summary.get("captured_cases") == count and summary.get("semantic_review_complete"):
        determined = summary.get("main", {}).get("all", {}).get("determined")
        if isinstance(determined, int) and 0 <= determined <= count:
            return "scored" if determined == count else "scored_with_unobservable_eof"
    return None


def score_run(run, captures, update, *, protocol, smoke_cases=()):
    destination = run / 'scores_kimi_k3'
    report = destination / 'streaming_summary.json'
    captures_digest = hashlib.sha256(captures.read_bytes()).hexdigest()
    if report.is_file() and not smoke_cases:
        summary = read_json(report)
        if status := scoring_status(summary, protocol, captures_digest, smoke=bool(smoke_cases)):
            return status
    venus_kimi.api_key()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    command = [str(RUNTIME), '-B', str(Path(__file__).with_name('omnilife_data_score.py')), 'score',
               '--predictions', str(captures), '--out', str(destination),
               '--judge-cache', str(run / 'judge_receipts')]
    if smoke_cases:
        command.extend(['--smoke-cases', *smoke_cases])
    log_path = run / 'scoring_kimi_k3.log'
    with log_path.open('ab') as log:
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        while True:
            update('scoring', run=run.name, child_pid=child.pid, log=str(log_path))
            try:
                if child.wait(timeout=30):
                    return 'score_failed'
                break
            except subprocess.TimeoutExpired:
                continue
    summary = read_json(report)
    if status := scoring_status(summary, protocol, captures_digest, smoke=bool(smoke_cases)):
        return status
    return 'needs_semantic_review'


def infer(run, ready, catalog, rows, mode, fps, gpus, phase, audio_device, env, update):
    outputs = []
    workers = []
    phase_dir = run / phase
    phase_dir.mkdir(exist_ok=True)
    try:
        for shard, gpu in enumerate(gpus):
            out = phase_dir / f'shard_{shard:02}'
            out.mkdir(exist_ok=True)
            capture = out / 'captures.jsonl'
            outputs.append(capture)
            if capture.is_file() and (out / 'COMPLETE.json').is_file():
                continue
            command = [str(RUNTIME), '-B', str(CODE / 'omnilife_native_worker.py'),
                       '--catalog', str(catalog), '--ready', str(ready), '--mode', mode,
                       '--fps', str(fps), '--shards', str(len(gpus)), '--shard-index', str(shard),
                       '--out-dir', str(out),
                       '--audio-device', audio_device, '--run-name', run.name]
            log = phase_dir / f'shard_{shard:02}.log'
            with log.open('ab') as stream:
                child = subprocess.Popen(command, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                                         stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            workers.append((child, gpu, log))
        while True:
            running = []
            for child, gpu, log in workers:
                status = child.poll()
                if status is None:
                    running.append({'pid': child.pid, 'gpu': gpu})
                elif status != 0:
                    raise RuntimeError(f'{run.name} {phase} GPU {gpu} exited {status}. See {log}')
            if not running:
                break
            update(phase, run=run.name, workers=running)
            time.sleep(20)
        destination = run / f'{phase}_captures.jsonl'
        aggregate(outputs, rows, destination)
        return destination
    finally:
        for child, _, _ in workers:
            if child.poll() is None:
                child.terminate()
        for child, _, _ in workers:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

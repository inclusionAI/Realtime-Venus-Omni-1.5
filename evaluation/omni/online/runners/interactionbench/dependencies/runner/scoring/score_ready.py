"""Pinned upstream InteractionBench data and Kimi-K3 v2 judge."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request

import venus_kimi

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
BENCH = Path('__VENUS_BENCHMARK_ROOT__')
CODE = BENCH / 'codes/interactionbench'
DATA = BENCH / 'sources/interactionbench'
JUDGE_SCOPE = f'moonshot-{venus_kimi.MODEL}-t{venus_kimi.TEMPERATURE:g}-v2'
TREE = 'f1bf0a44410e5c76f277019549b5365403c492da'
PINS = {
    'interactionbench/metrics.py': '__VENUS_SHA256_059__',
    'interactionbench/evaluate.py': '__VENUS_SHA256_060__',
    'interactionbench/data.py': '__VENUS_SHA256_061__',
    'interactionbench/mcq.py': '__VENUS_SHA256_062__',
    'interactionbench/judges/base.py': '__VENUS_SHA256_063__',
    'interactionbench/judges/api.py': '__VENUS_SHA256_064__',
    'benchmark/splits/all1060.txt': '__VENUS_SHA256_047__',
}
OPTIONS_SHA = '__VENUS_SHA256_046__'
ANSWER_KEY_SHA = '__VENUS_SHA256_048__'

JUDGE_RESPONSE_BUDGET_POLICY = dict(
    initial_max_tokens=4096, max_tokens_on_missing_numeric_length=(8192, 16384),
    maximum_max_tokens=16384, maximum_responses_per_uncached_prompt=5,
    escalation_condition='no official numeric match in final content and finish_reason=length',
    model=venus_kimi.MODEL, endpoint=venus_kimi.ENDPOINT, temperature=venus_kimi.TEMPERATURE,
    unchanged='official v2 prompt/parser; urllib transport; HTTP retry policy',
    reasoning_content_used_for_verdict=False,
    exhausted_policy='raise before cache write; preserve all prior valid cache rows')


class JudgeRequestRejected(RuntimeError):
    """An HTTP rejection that live scoring should not retry."""


class NumericVerdictRetriesExhausted(RuntimeError):
    """Five responses lacked an official numeric verdict; no verdict was cached."""


def make_judge(judgeapi, judgebase, work):
    """Keep the pinned v2 prompt, parser and retries, with Moonshot-only credentials."""
    credential = venus_kimi.api_key()
    opener = urllib.request.build_opener(venus_kimi.RejectRedirects())
    # The upstream cache key covers the example only, not the judge settings.
    cache = work / f'{JUDGE_SCOPE}_cache.jsonl'
    ledger = work / f'{JUDGE_SCOPE}_retry_ledger.jsonl'

    class AuditedOriginalJudge(judgeapi.APIJudge):
        def _generate(self, prompt):
            prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
            budget = JUDGE_RESPONSE_BUDGET_POLICY['initial_max_tokens']
            for response_index in range(1, JUDGE_RESPONSE_BUDGET_POLICY['maximum_responses_per_uncached_prompt'] + 1):
                payload = venus_kimi.request_payload({
                    'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': budget})
                request = urllib.request.Request(venus_kimi.ENDPOINT,
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {credential}'})
                for http_attempt in range(self.max_retries):
                    try:
                        with opener.open(request, timeout=self.timeout_s) as response:
                            body = json.load(response)
                        break
                    except urllib.error.HTTPError as error:
                        error.close()
                        if 300 <= error.code < 500 and error.code not in (408, 425, 429):
                            hint = ' Check MOONSHOT_API_KEY.' if error.code in (401, 403) else ''
                            raise JudgeRequestRejected(
                                f'Moonshot rejected the scoring request (HTTP {error.code}).{hint}') from None
                        if error.code not in (429, 500, 502, 503) or http_attempt == self.max_retries - 1:
                            raise RuntimeError(f'Moonshot scoring failed (HTTP {error.code})') from None
                        time.sleep(10 * (2 ** http_attempt))
                else:
                    raise RuntimeError('Original judge HTTP retry loop returned no response')
                choice = body['choices'][0]
                message = choice['message']
                raw = message.get('content') or ''
                assert isinstance(raw, str), 'Judge final content is not text'
                reasoning = message.get('reasoning_content') or ''
                valid = bool(judgebase._SCORE_RE.search(raw))
                usage = body.get('usage') or {}
                safe_usage = {key: value for key, value in usage.items()
                    if key in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                    and type(value) is int and value >= 0}
                event = dict(prompt_sha256=prompt_sha, response_index=response_index,
                    model=venus_kimi.MODEL, endpoint=venus_kimi.ENDPOINT, temperature=venus_kimi.TEMPERATURE,
                    max_tokens=budget, http_attempts=http_attempt + 1,
                    finish_reason=choice.get('finish_reason'), usage=safe_usage,
                    final_content_characters=len(raw), final_content_utf8_bytes=len(raw.encode()),
                    final_content_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                    reasoning_content_characters=len(reasoning) if isinstance(reasoning, str) else None,
                    reasoning_content_sha256=hashlib.sha256(reasoning.encode()).hexdigest()
                        if isinstance(reasoning, str) else None,
                    official_numeric_match=valid, cached_by_this_method=False)
                if valid:
                    event['score'] = judgebase.parse_score(raw)
                # No prompt, response text, reasoning, key or authorization header
                # is written. The parent APIJudge caches only a valid return.
                with ledger.open('a') as output:
                    output.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                    output.flush()
                    os.fsync(output.fileno())
                if valid:
                    return raw
                if choice.get('finish_reason') == 'length':
                    budget = min(budget * 2, JUDGE_RESPONSE_BUDGET_POLICY['maximum_max_tokens'])
            raise NumericVerdictRetriesExhausted(
                f'No official numeric verdict after 5 responses; prompt_sha256={prompt_sha}; valid cache preserved')

    return AuditedOriginalJudge(
        model=venus_kimi.MODEL, base_url=venus_kimi.BASE_URL, api_key_env='MOONSHOT_API_KEY',
        cache_path=cache, prompt_version='v2', max_tokens=4096, max_retries=2)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for part in iter(lambda: source.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic(path, value, immutable=False):
    # Source policy contains tuples (checkpoint cadence and budget sequences).
    # Compare their JSON representation so a cache-preserving restart is
    # idempotent after the first on-disk tuple-to-array conversion.
    value = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    if immutable and path.exists():
        assert read(path) == value, ('Published artifact changed', str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def sources():
    manifest = read(CODE / 'SOURCE_MANIFEST.json')
    assert manifest['repository'] == 'Espere-1119-Song/InteractionBench'
    assert manifest['tree_sha'] == TREE and not manifest.get('errors')
    files = {str(CODE / 'SOURCE_MANIFEST.json'): sha(CODE / 'SOURCE_MANIFEST.json')}
    for row in manifest['files']:
        rel = Path(row['path'])
        assert not rel.is_absolute() and '..' not in rel.parts
        p = CODE / rel
        assert sha(p) == row['sha256'], str(p)
        files[str(p)] = row['sha256']
    assert all(files[str(CODE / rel)] == expected for rel, expected in PINS.items())
    assert sha(DATA / 'mcq/mcq_options_v4.jsonl') == OPTIONS_SHA
    assert sha(DATA / 'mcq/mcq_key_v4.jsonl') == ANSWER_KEY_SHA
    for rel in ('mcq/mcq_options_v4.jsonl', 'mcq/mcq_key_v4.jsonl'):
        files[str(DATA / rel)] = sha(DATA / rel)
    for p in sorted((DATA / 'annotations').rglob('*.json')):
        files[str(p)] = sha(p)
    assert len([p for p in files if p.startswith(str(DATA / 'annotations') + '/')]) == 812
    sys.path.insert(0, str(CODE))
    import interactionbench.data as data
    import interactionbench.evaluate as evaluation
    import interactionbench.judges.base as judgebase
    import interactionbench.judges.api as judgeapi
    assert all(Path(module.__file__).resolve().is_relative_to(CODE) for module in
        (data, evaluation, judgebase, judgeapi))
    items = {item.item_id: item for item in data.iter_items(data.load_benchmark(DATA))}
    ids = [line.strip() for line in (CODE / 'benchmark/splits/all1060.txt').read_text().splitlines() if line.strip()]
    assert len(ids) == len(set(ids)) == len(items) == 1060 and set(ids) == set(items)
    options, key = rows(DATA / 'mcq/mcq_options_v4.jsonl'), rows(DATA / 'mcq/mcq_key_v4.jsonl')
    assert len(options) == len(key) == 688
    assert len({r['item_id'] for r in options}) == len({r['item_id'] for r in key}) == 688
    assert {r['item_id'] for r in options} == {r['item_id'] for r in key}
    assert {r['item_id'] for r in options} <= set(items)
    return files, items, evaluation, judgebase, judgeapi

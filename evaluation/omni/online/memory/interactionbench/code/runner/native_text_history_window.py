"""Limit media KV to the configured window and retain question and answer states.

On media eviction, retain verified question and answer token spans and
reanchor their keys with the decoder's RoPE helper. Those states may carry
context from earlier in the stream.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import wraps

POLICY = 'all_task_and_response_text_kv_reanchored_media_12s'


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _layers(cache):
    if cache is None:
        return []
    if hasattr(cache, 'key_cache') and hasattr(cache, 'value_cache'):
        _require(len(cache.key_cache) == len(cache.value_cache), 'Unequal native K/V layer counts')
        return list(zip(cache.key_cache, cache.value_cache))
    return [(layer[0], layer[1]) for layer in cache]


def _cache_shape(cache):
    pairs = _layers(cache)
    lengths = []
    for key, value in pairs:
        _require(key.ndim == value.ndim == 4, 'Native KV must have four dimensions')
        _require(key.shape[:3] == value.shape[:3], 'Native K/V geometry differs')
        lengths.append(int(key.shape[2]))
    _require(not lengths or len(set(lengths)) == 1, 'Native layers have unequal cache lengths')
    return lengths


def _public_span(span):
    return {k: copy.deepcopy(span[k]) for k in
            ('kind', 'source_unit_id', 'cache_start', 'cache_end', 'token_ids', 'proof')}


class NativeTextHistoryWindow:
    """Attach after ``duplex.prepare``; create a fresh manager for every item.

    Call before_prefill(unit, text), native streaming_prefill, after_prefill,
    before_generate(), native streaming_generate, after_generate(unit, result).
    The manager must replace the old generation-end context eviction path.
    """

    def __init__(self, duplex, *, window_seconds=8.0, expected_fps=2):
        _require(float(window_seconds) in (4.0, 6.0, 8.0), 'Unsupported media window length')
        _require(expected_fps == 2, 'This evaluation uses 2 FPS and 500 ms units')
        self.duplex, self.decoder = duplex, duplex.decoder
        self.window_seconds, self.expected_fps = float(window_seconds), int(expected_fps)
        d = self.decoder
        _require(not getattr(d, '_taskonce_text_window', None), 'Native text window already attached')
        _require(not d._unit_history and d._pending_unit_id is None and d._next_unit_id == 0,
                 'Attach the text window only to a newly prepared item')
        _require(d._window_config.sliding_window_mode == 'context' and d._window_enabled,
                 'Native context window must be enabled')
        _require(d._position_offset == 0, 'New item has a nonzero native position offset')
        _require(not d._previous_text and not d._previous_token_ids,
                 'New item contains an old previous-text region')
        _require(getattr(duplex, 'ls_mode', 'explicit') == 'explicit',
                 'Committed-ID/cache accounting requires native explicit listen/speak mode')
        for name in ('_slice_cache', '_concat_caches', '_reindex_rope_for_cache'):
            _require(callable(getattr(d, name, None)), 'Missing native cache helper: ' + name)
        self.system_length = d.get_cache_length()
        _require(self.system_length == d._system_preserve_length, 'Initial cache is not pure prepared system')
        self.system_prefix_length = d._preserve_prefix_length
        self.system_suffix_ids = list(d._suffix_token_ids)
        self.active, self.archived = [], []
        self.question_token_ids, self.question_source_unit_id = [], None
        self.phase, self.pending = 'idle', None
        self._orig = {name: getattr(d, name) for name in
                      ('feed', 'embed_token', 'embed_tokens', 'enforce_window', 'enforce_window_with_context')}
        self._embedding_origins, self._feeds = {}, []
        self.special_ids = set(getattr(d, '_all_special_ids', ()))
        self.special_ids.update(getattr(duplex.tokenizer, 'all_special_ids', ()))
        for attr in ('unit_token_id', 'listen_token_id', 'chunk_eos_token_id', 'turn_eos_token_id'):
            value = getattr(duplex, attr, None)
            if value is not None:
                self.special_ids.add(int(value))
        for name in ('<unit>', '</unit>', '<image>', '</image>', '<slice>', '</slice>',
                     '<|listen|>', '<|speak|>', '<|chunk_eos|>', '<|chunk_tts_eos|>',
                     '<|turn_eos|>', '<|tts_bos|>', '<|tts_eos|>', '<|audio_start|>', '<|audio_end|>'):
            value = duplex.tokenizer.convert_tokens_to_ids(name)
            if value is not None and value != getattr(duplex.tokenizer, 'unk_token_id', None):
                self.special_ids.add(int(value))
        for name in ('embed_token', 'embed_tokens'):
            original = self._orig[name]

            def embed(ids, _original=original):
                tensor = _original(ids)
                values = [ids] if isinstance(ids, int) else (
                    ids.detach().reshape(-1).tolist() if hasattr(ids, 'detach') else list(ids))
                values = [int(value) for value in values]
                if self.phase in ('prefill', 'generate'):
                    self._embedding_origins[id(tensor)] = (tensor, values)
                return tensor

            setattr(d, name, embed)

        @wraps(self._orig['feed'])
        def feed(embeds, *args, **kwargs):
            _require(self.phase in ('prefill', 'generate'), 'Unexpected native feed outside an active unit')
            _require(embeds.ndim == 2, 'Unexpected native feed tensor rank')
            start = d.get_cache_length()
            origin = self._embedding_origins.pop(id(embeds), None)
            ids = origin[1] if origin is not None and origin[0] is embeds else None
            if ids is not None:
                _require(len(ids) == int(embeds.shape[0]), 'Token embedding row count differs from IDs')
            if self.phase == 'generate':
                _require(ids is not None, 'Generation fed an unproven/non-token embedding')
            result = self._orig['feed'](embeds, *args, **kwargs)
            end = d.get_cache_length()
            _require(end - start == int(embeds.shape[0]), 'Native feed cache delta differs from embedding rows')
            _cache_shape(d.cache)
            self._feeds.append(dict(cache_start=start, cache_end=end, token_ids=ids,
                                    token_embedding_proven=ids is not None,
                                    return_logits=bool(kwargs.get('return_logits', args[0] if args else False))))
            return result

        d.feed = feed
        d.enforce_window = self._generation_end_enforcement
        d.enforce_window_with_context = self._generation_end_enforcement
        d._taskonce_text_window = self

    def close(self, *, abort=False):
        """Detach before the next prepare; no cache or turn state is reset here."""
        _require(abort or self.phase == 'idle', 'Cannot detach in the middle of a native unit; use abort=True after an error')
        for name, original in self._orig.items():
            setattr(self.decoder, name, original)
        self.decoder._taskonce_text_window = None

    def _snapshot(self):
        lengths = _cache_shape(self.decoder.cache)
        return dict(cache_tokens=self.decoder.get_cache_length(), layer_cache_lengths=lengths,
                    fixed_system_tokens=self.system_length,
                    archived_text_tokens=sum(len(s['token_ids']) for s in self.archived),
                    active_unit_tokens=sum(u['cache_end'] - u['cache_start'] for u in self.active),
                    active_media_unit_ids=[u['unit_id'] for u in self.active],
                    active_media_intervals=[dict(unit_id=u['unit_id'], start=u['start'], end=u['end']) for u in self.active],
                    archived_text_spans=[_public_span(s) for s in self.archived],
                    next_unit_id=self.decoder._next_unit_id,
                    native_pending_unit_id=self.decoder._pending_unit_id)

    def _assert_layout(self):
        d = self.decoder
        offset = self.system_length
        for span in self.archived:
            _require(span['cache_start'] == offset, 'Archived text is not contiguous after the fixed system')
            _require(span['cache_end'] - offset == len(span['token_ids']), 'Archived text span length mismatch')
            _require(not set(span['token_ids']) & self.special_ids, 'Archived text includes a native control/media token')
            offset = span['cache_end']
        _require([u['unit_id'] for u in self.active] == [u['unit_id'] for u in d._unit_history],
                 'Native unit registration differs from managed active media units')
        for unit, native in zip(self.active, d._unit_history):
            _require(unit['cache_start'] == offset, 'Active native unit layout contains an unknown gap')
            _require(native['length'] == unit['cache_end'] - offset, 'Native unit length differs from managed length')
            for span in unit['text_spans']:
                _require(offset <= span['cache_start'] < span['cache_end'] <= unit['cache_end'], 'Text escaped its source unit')
            offset = unit['cache_end']
        _require(offset == d.get_cache_length(), 'Managed layout does not cover the actual native cache')
        _require(d._system_preserve_length == self.system_length + sum(len(s['token_ids']) for s in self.archived),
                 'Protected native cache length differs from system plus archived text')
        _cache_shape(d.cache)

    def before_prefill(self, unit, text):
        _require(self.phase == 'idle' and self.pending is None, 'Previous native unit was not completed')
        self._assert_layout()
        uid = int(unit['unit_index'])
        start, end = float(unit['start']), float(unit['end'])
        _require(uid == self.decoder._next_unit_id and math.isfinite(start) and math.isfinite(end), 'Invalid next native unit')
        _require(0 <= start < end and end - start <= 1.0 / self.expected_fps + 1e-8, 'Unit exceeds supported cadence')
        if self.active:
            _require(abs(start - self.active[-1]['end']) < 1e-8, 'Native media timeline is discontinuous')
        _require(text is None or (isinstance(text, str) and bool(text)), 'Task text must be nonempty or None')
        _require(text is None or self.question_source_unit_id is None, 'Question was injected more than once in this item')
        if 'question_visible' in unit:
            _require(text is None or unit['question_visible'], 'Question injected before its release')
        if 'task_release_event' in unit:
            _require((text is not None) == bool(unit['task_release_event']), 'Task injection does not match release event')
        before = self._snapshot()
        expired = [u for u in self.active if u['start'] < end - self.window_seconds - 1e-8]
        # A release can split a normal chunk. Retain at most N-1 previous
        # media units as well as respecting the time cutoff; never expose N+1.
        expired_count = max(len(expired), len(self.active) + 1 - round(self.window_seconds * self.expected_fps))
        expired = self.active[:expired_count]
        _require(self.active[:len(expired)] == expired, 'Expired media units are not a chronological prefix')
        evicted = self._compact(expired) if expired else []
        self._assert_layout()
        after = self._snapshot()
        self.pending = dict(unit=copy.deepcopy(unit), text=text, unit_cache_start=self.decoder.get_cache_length(),
                            before=before, after_eviction=after, evicted_media_units=evicted)
        self.phase, self._feeds, self._embedding_origins = 'prefill', [], {}
        return dict(policy=POLICY, before=before, after=after, evicted_media_units=copy.deepcopy(evicted),
                    media_cutoff_s=end - self.window_seconds, question_injected_this_unit=text is not None)

    def _compact(self, expired):
        d, old_cache = self.decoder, self.decoder.cache
        kept_units = self.active[len(expired):]
        promoted = [copy.deepcopy(span) for unit in expired for span in unit['text_spans']]
        all_archived = copy.deepcopy(self.archived) + promoted
        # Existing archived text is already a contiguous pure-text block;
        # copy it once instead of concatenating its individual token spans.
        old_protected_end = self.system_length + sum(len(s['token_ids']) for s in self.archived)
        segments = [(0, old_protected_end, None)]
        segments += [(s['cache_start'], s['cache_end'], s) for s in promoted]
        if kept_units:
            # The complete active tail remains contiguous and shares one RoPE
            # translation, even though metadata still tracks each media unit.
            segments.append((kept_units[0]['cache_start'], kept_units[-1]['cache_end'], kept_units))
        target, new_cache, dropped = 0, None, []
        for old_start, old_end, record in segments:
            length = old_end - old_start
            if not length:
                continue
            fragment = d._slice_cache(old_start, old_end, clone=True)
            _require(len(_cache_shape(fragment)) == len(_cache_shape(old_cache)), 'Native slice lost cache layers')
            if old_start != target:
                fragment = d._reindex_rope_for_cache(fragment, old_start, target, length)
            _require(all(n == length for n in _cache_shape(fragment)), 'Native RoPE helper changed cache span length')
            new_cache = d._concat_caches(new_cache, fragment)
            if isinstance(record, list):
                shift = target - old_start
                for retained_unit in record:
                    retained_unit['cache_start'] += shift
                    retained_unit['cache_end'] += shift
                    for span in retained_unit['text_spans']:
                        span['cache_start'] += shift
                        span['cache_end'] += shift
            elif record is not None:
                shift = target - old_start
                record['cache_start'], record['cache_end'] = target, target + length
                if 'text_spans' in record:
                    for span in record['text_spans']:
                        span['cache_start'] += shift
                        span['cache_end'] += shift
            target += length
        _require(all(n == target for n in _cache_shape(new_cache)), 'Native concat did not compact every layer')
        for unit in expired:
            full = unit['cache_end'] - unit['cache_start']
            text = sum(len(s['token_ids']) for s in unit['text_spans'])
            dropped.append(dict(unit_id=unit['unit_id'], start=unit['start'], end=unit['end'],
                                removed_full_unit_tokens=full, retained_pure_text_tokens=text,
                                dropped_media_and_control_tokens=full - text))
        d.cache = new_cache
        # Native feed computes positions from the physical cache length. The
        # helpers already reanchored every retained fragment onto dense positions.
        d._position_offset = 0
        self.archived, self.active = all_archived, kept_units
        ids = {u['unit_id'] for u in expired}
        d._unit_history = [u for u in d._unit_history if u['unit_id'] not in ids]
        d._system_preserve_length = self.system_length + sum(len(s['token_ids']) for s in self.archived)
        d._total_dropped_tokens += sum(x['dropped_media_and_control_tokens'] for x in dropped)
        d._total_dropped_units += len(dropped)
        d._sliding_event_count += 1
        return dropped

    def after_prefill(self, unit, text):
        _require(self.phase == 'prefill' and self.pending['unit'] == unit and self.pending['text'] == text,
                 'Prefill receipt does not match pending native unit')
        d = self.decoder
        _require(d._pending_unit_id == unit['unit_index'], 'Native prefill did not register the expected unit')
        schema = list(self.duplex._current_unit_prefill_tokens)
        width = sum(1 if isinstance(value, int) else int(value[1]) for value in schema)
        _require(width == d.get_cache_length() - self.pending['unit_cache_start'], 'Native schema/cache widths disagree')
        _require(self._feeds and self._feeds[-1]['cache_end'] == d.get_cache_length(), 'Missing native prefill feeds')
        question_spans = []
        if text is not None:
            ids = list(self.duplex.tokenizer.encode(text, add_special_tokens=False))
            _require(ids and not set(ids) & self.special_ids, 'Task must consist only of plain text tokens')
            last = self._feeds[-1]
            _require(last['token_embedding_proven'] and last['token_ids'] == ids,
                     'Actual final feed is not the native embedding of the released task')
            _require(schema[-len(ids):] == ids, 'Released task token IDs differ from native schema')
            _require(last['return_logits'] and self.duplex.pending_logits is not None,
                     'Native decision logits were not evaluated after the task text')
            span = dict(kind='question', source_unit_id=unit['unit_index'],
                        cache_start=last['cache_start'], cache_end=last['cache_end'], token_ids=ids,
                        proof='native_embed_token_identity_and_prefill_schema_suffix')
            question_spans.append(span)
            self.question_token_ids, self.question_source_unit_id = ids, unit['unit_index']
        self.pending.update(prefill_feeds=copy.deepcopy(self._feeds), text_spans=question_spans,
                            native_schema=schema, prefill_end=d.get_cache_length())
        self.phase, self._embedding_origins = 'prefilled', {}
        return dict(policy=POLICY, actual_prefill_feeds=copy.deepcopy(self._feeds), native_schema=schema,
                    question_injected_this_unit=text is not None,
                    question_token_ids=list(self.question_token_ids), question_source_unit_id=self.question_source_unit_id,
                    prefill_cache_tokens=d.get_cache_length(), all_layer_cache_lengths=_cache_shape(d.cache),
                    token_embedding_and_schema_verified=True)

    def before_generate(self):
        _require(self.phase == 'prefilled', 'Generate must follow a verified prefill')
        self.pending['total_ids_before'] = list(self.duplex.total_ids)
        self.phase, self._feeds, self._embedding_origins = 'generate', [], {}

    def _generation_end_enforcement(self, *args, **kwargs):
        _require(self.phase == 'generate' and not args and not kwargs,
                 'Unexpected native automatic window enforcement')
        _require(self.decoder._pending_unit_id is None and self.pending is not None,
                 'Native generation enforced its window before registering the completed unit')
        _require(len(self.decoder._unit_history) == len(self.active) + 1,
                 'Native generation registration is incomplete')
        self.pending['native_automatic_eviction_intercepted'] = True
        return False

    def after_generate(self, unit, result, native=None):
        _require(self.phase == 'generate' and self.pending['unit'] == unit, 'Generated unit does not match pending input')
        _require(self.pending.get('native_automatic_eviction_intercepted'), 'Native generation-end eviction was not intercepted')
        _require(isinstance(result, dict) and type(result.get('is_listen')) is bool, 'Native result has no listen decision')
        before_ids, actual_ids = self.pending['total_ids_before'], list(self.duplex.total_ids)
        _require(actual_ids[:len(before_ids)] == before_ids, 'Native committed-ID prefix changed')
        committed = actual_ids[len(before_ids):]
        fed_ids = [token for feed in self._feeds for token in feed['token_ids']]
        _require(committed and committed == fed_ids, 'Native committed IDs differ from actual generated KV rows')
        _require(committed[-1] == self.duplex.tokenizer.convert_tokens_to_ids('</unit>'), 'Generated unit has no terminator')
        spans = list(self.pending['text_spans'])
        answer_ids = []
        for feed in self._feeds:
            run, run_start = [], None
            for index, token in enumerate(feed['token_ids']):
                if token not in self.special_ids:
                    if run_start is None:
                        run_start = feed['cache_start'] + index
                    run.append(token)
                if token in self.special_ids or index == len(feed['token_ids']) - 1:
                    if run:
                        if spans and spans[-1]['kind'] == 'answer' and spans[-1]['cache_end'] == run_start:
                            spans[-1]['cache_end'] += len(run)
                            spans[-1]['token_ids'].extend(run)
                        else:
                            spans.append(dict(kind='answer', source_unit_id=unit['unit_index'], cache_start=run_start,
                                              cache_end=run_start + len(run), token_ids=list(run),
                                              proof='native_generated_embed_token_identity_and_committed_ids'))
                        answer_ids.extend(run)
                        run, run_start = [], None
        _require(not result['is_listen'] or not answer_ids, 'Native listen unit contained spoken text tokens')
        entry = dict(unit_id=unit['unit_index'], start=float(unit['start']), end=float(unit['end']),
                     cache_start=self.pending['unit_cache_start'], cache_end=self.decoder.get_cache_length(), text_spans=spans)
        self.active.append(entry)
        self._assert_layout()
        after = self._snapshot()
        kept = [_public_span(span) for span in self.archived]
        kept += [_public_span(span) for u in self.active for span in u['text_spans']]
        receipt = dict(policy=POLICY, history_seconds=self.window_seconds, visual_fps=self.expected_fps,
                       unit_index=unit['unit_index'], unit_start=float(unit['start']), unit_end=float(unit['end']),
                       before=self.pending['before'], after_eviction=self.pending['after_eviction'], after=after,
                       evicted_media_units=copy.deepcopy(self.pending['evicted_media_units']),
                       active_media_unit_ids=[u['unit_id'] for u in self.active],
                       kept_text_spans=kept, kept_text_token_ids_sha256=_digest([t for s in kept for t in s['token_ids']]),
                       question_token_ids=list(self.question_token_ids), question_source_unit_id=self.question_source_unit_id,
                       question_injected_this_unit=self.pending['text'] is not None,
                       actual_prefill_feeds=self.pending['prefill_feeds'], actual_generation_feeds=copy.deepcopy(self._feeds),
                       native_prefill_schema=self.pending['native_schema'], committed_ids=committed,
                       complete_generated_text=self.duplex.tokenizer.decode(committed, skip_special_tokens=True),
                       pure_answer_token_ids=answer_ids, native_result_text=result.get('text'),
                       native_is_listen=result['is_listen'], native_automatic_eviction_intercepted=True,
                       no_text_replayed=True, no_prepare_reset=True, all_layers_compacted_together=True,
                       special_token_ids=sorted(self.special_ids))
        validate_history_receipt(receipt, unit=unit, history_seconds=self.window_seconds)
        self.phase, self.pending, self._feeds, self._embedding_origins = 'idle', None, [], {}
        return receipt


def validate_history_receipt(receipt, *, unit=None, history_seconds=8.0):
    """Audit serialized layout/span evidence without importing torch or a model."""
    r = receipt
    _require(r['policy'] == POLICY and r['history_seconds'] == history_seconds and history_seconds in (4.0, 6.0, 8.0), 'Incompatible text/media history policy')
    _require(r['no_text_replayed'] and r['no_prepare_reset'] and r['all_layers_compacted_together']
             and r['native_automatic_eviction_intercepted'], 'Native state/window integrity proof is incomplete')
    if unit is not None:
        _require(r['unit_index'] == unit['unit_index'] and r['unit_start'] == unit['start'] and r['unit_end'] == unit['end'],
                 'Window receipt belongs to another unit')
    after = r['after']
    _require(after['layer_cache_lengths'] and all(n == after['cache_tokens'] for n in after['layer_cache_lengths']),
             'Some native layers were not compacted')
    _require(after['cache_tokens'] == after['fixed_system_tokens'] + after['archived_text_tokens'] + after['active_unit_tokens'] + after.get('visual_history_tokens', 0) + after.get('history_structure_tokens', 0) + after.get('history_attached_answer_tokens', 0),
             'Cache contains unaccounted tokens')
    intervals = after['active_media_intervals']
    ids = [u['unit_id'] for u in intervals]
    _require(ids == r['active_media_unit_ids'] == after['active_media_unit_ids'], 'Active media ID proof disagrees')
    _require(ids and ids[-1] == r['unit_index'] and len(ids) == len(set(ids)), 'Active media sequence is incomplete')
    _require(len(ids) <= round(history_seconds * r['visual_fps']), 'Native cache exceeds the media-unit cap')
    _require(all(r['unit_end'] - history_seconds - 1e-8 <= u['start'] < u['end'] <= r['unit_end'] for u in intervals),
             'Out-of-window or future media remains in native cache')
    special = set(r['special_token_ids'])
    spans = r['kept_text_spans']
    previous_end = after['fixed_system_tokens']
    for span in spans:
        _require(span['kind'] in ('question', 'answer') and span['token_ids'], 'Retained span has no Q/A text')
        _require(span['cache_end'] - span['cache_start'] == len(span['token_ids']), 'Retained token/span widths disagree')
        _require(previous_end <= span['cache_start'] < span['cache_end'] <= after['cache_tokens'], 'Retained text overlaps or escapes cache')
        _require(not set(span['token_ids']) & special, 'Retained pure text contains a media/control token')
        _require(span['proof'] in ('native_embed_token_identity_and_prefill_schema_suffix',
                                  'native_generated_embed_token_identity_and_committed_ids'), 'Text embedding provenance is missing')
        previous_end = span['cache_end']
    questions = [s for s in spans if s['kind'] == 'question']
    _require(len(questions) == int(r['question_source_unit_id'] is not None), 'Question retained zero or multiple times')
    if questions:
        _require(questions[0]['token_ids'] == r['question_token_ids']
                 and questions[0]['source_unit_id'] == r['question_source_unit_id'], 'Original task tokens were changed or lost')
    else:
        _require(not r['question_token_ids'], 'Question IDs exist before task release')
    _require(_digest([t for s in spans for t in s['token_ids']]) == r['kept_text_token_ids_sha256'], 'Retained text digest differs')
    _require([t for feed in r['actual_generation_feeds'] for t in feed['token_ids']] == r['committed_ids'],
             'Generated cache does not correspond to committed IDs')
    for evicted in r['evicted_media_units']:
        _require(evicted['unit_id'] not in ids and evicted['dropped_media_and_control_tokens'] > 0,
                 'Evicted unit still retained its whole media block')
        _require(evicted['removed_full_unit_tokens'] == evicted['retained_pure_text_tokens']
                 + evicted['dropped_media_and_control_tokens'], 'Eviction accounting differs')
    return dict(verified=True, policy=POLICY, cache_tokens=after['cache_tokens'],
                active_media_units=len(ids), retained_text_tokens=sum(len(s['token_ids']) for s in spans),
                question_retained=bool(questions), evicted_media_units=len(r['evicted_media_units']))

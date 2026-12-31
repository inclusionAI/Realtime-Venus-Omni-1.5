"""Add a bounded visual-only region to the native task-once QA window."""
from copy import deepcopy
from importlib import import_module

import torch

from native_text_history_window import NativeTextHistoryWindow, _cache_shape
from tiered_history import LEVEL1_FRAMES, LEVEL2_SLOTS, TieredVisualHistory
from top8_history import SCORE_EVERY, ScoreBatch, Top8VisualHistory, _active_batch, install_attention_dispatch
from uniform_history import UniformVisualHistory, VISUAL_TOKENS

RECENT = 6
RECENT_FPS = 2
HISTORY = 768
POLICIES = ('recent', 'fifo', 'uniform', 'top8', 'tiered')


def require(value, message):
    if not value:
        raise RuntimeError(message)


class VisualWindow(NativeTextHistoryWindow):
    # Reuse the established selection logic; the task-once window owns cache
    # layout, the intact question/answers and the provenance of visual spans.
    def __init__(self, duplex, policy):
        super().__init__(duplex, window_seconds=RECENT, expected_fps=RECENT_FPS)
        require(policy in POLICIES, 'Unknown visual budget policy')
        self.policy = policy
        self.visual_offsets = {}
        self.ranker = None
        self.realign = import_module(type(self.decoder).__module__).realign_rotary_suffix
        self.decoder._benchmark_uniform_visual_tokens = 0
        self.decoder._benchmark_level2_visual_tokens = 0
        if policy != 'recent':
            ranker_type = {'fifo': UniformVisualHistory, 'uniform': UniformVisualHistory,
                           'top8': Top8VisualHistory, 'tiered': TieredVisualHistory}[policy]
            self.ranker = ranker_type.__new__(ranker_type)
            self.ranker.decoder = self.decoder
            self.ranker.history_frames = 12 if policy == 'fifo' else LEVEL1_FRAMES if policy == 'tiered' else 96
            self.ranker.slots_per_frame = 64 if policy == 'fifo' else 8
            self.ranker.reset()
            if policy in ('top8', 'tiered'):
                llm = self.decoder.m
                require(not llm.training and llm.config._attn_implementation == 'sdpa', 'Expected frozen SDPA decoder')
                self.ranker.attention_ids = {id(layer.self_attn) for layer in llm.model.layers}
                self.ranker.n_layers = len(llm.model.layers)
                install_attention_dispatch()
                self.scored_feed = self.decoder.feed
                self.decoder.feed = self._feed

    def close(self, *, abort=False):
        try:
            super().close(abort=abort)
        finally:
            if self.policy in ('top8', 'tiered') and self.decoder.feed == self._feed:
                self.decoder.feed = self.scored_feed

    @property
    def visual_count(self):
        return self.decoder._benchmark_uniform_visual_tokens

    def _snapshot(self):
        result = super()._snapshot()
        result['visual_history_tokens'] = self.visual_count
        result['visual_level2_tokens'] = self.decoder._benchmark_level2_visual_tokens
        return result

    def _assert_layout(self):
        actual_system = self.system_length
        try:
            # The contiguous visual block is immediately after the real system.
            # Reuse the strict layout assertions for the protected prefix and QA.
            self.system_length += self.visual_count
            super()._assert_layout()
        finally:
            self.system_length = actual_system
        require(self.visual_count <= (0 if self.policy == 'recent' else HISTORY), 'Visual history exceeds its hard cap')
        level2 = self.decoder._benchmark_level2_visual_tokens
        require(0 <= level2 <= self.visual_count and level2 <= (LEVEL2_SLOTS if self.policy == 'tiered' else 0), 'Invalid L2 budget')
        if self.policy == 'tiered':
            require(self.visual_count - level2 <= LEVEL1_FRAMES * 8, 'Invalid L1 budget')

    def after_prefill(self, unit, text):
        result = super().after_prefill(unit, text)
        cursor, offsets = 0, []
        for slot in result['native_schema']:
            if isinstance(slot, (list, tuple)):
                require(tuple(slot) == ('img', VISUAL_TOKENS), 'Unexpected nonvisual or sliced frame feed')
                offsets.append(cursor)
                cursor += VISUAL_TOKENS
            else:
                cursor += 1
        require(len(offsets) == 1, 'Expected exactly one 64-slot image per unit')
        self.visual_offsets[unit['unit_index']] = offsets[0]
        return result

    def _feed(self, embeds, return_logits=False):
        d = self.decoder
        uid = d._pending_unit_id
        if (self.phase != 'prefill' or uid is None or (uid + 1) % SCORE_EVERY or not self.active
                or embeds.ndim != 2 or embeds.size(0) != VISUAL_TOKENS + 2
                or d.get_cache_length() != self.pending['unit_cache_start'] + 1):
            return self.scored_feed(embeds, return_logits=return_logits)
        ids = [unit['unit_id'] for unit in self.active]
        starts = torch.tensor([u['cache_start'] + self.visual_offsets[u['unit_id']] for u in self.active],
                              device=embeds.device, dtype=torch.long)
        indices = (starts[:, None] + torch.arange(VISUAL_TOKENS, device=embeds.device)).flatten()
        size = indices.numel()
        if self.policy == 'tiered':
            level2 = d._benchmark_level2_visual_tokens
            indices = torch.cat((indices, torch.arange(self.system_length + level2,
                                                       self.system_length + self.visual_count, device=embeds.device)))
        scores = torch.empty((self.ranker.n_layers, indices.numel()), device=embeds.device, dtype=torch.float32)
        batch = ScoreBatch(self.ranker, indices, scores)
        token = _active_batch.set(batch)
        try:
            result = self.scored_feed(embeds, return_logits=return_logits)
        finally:
            _active_batch.reset(token)
        require(len(batch.seen) == self.ranker.n_layers, 'Visual attention scores missed decoder layers')
        self.ranker.update_scores(ids, scores[:, :size].reshape(self.ranker.n_layers, -1, VISUAL_TOKENS), scores[:, size:])
        self.ranker.scoring_chunks += 1
        return result

    def _compact(self, expired):
        if self.ranker is None:
            for unit in expired:
                self.visual_offsets.pop(unit['unit_id'])
            return super()._compact(expired)
        # Process the chronological expired prefix in order.
        return [self._compact_one(unit) for unit in expired]

    def _compact_one(self, unit):
        d, cache = self.decoder, self.decoder.cache
        require(self.active[0] is unit, 'Visual retirement is not the oldest active unit')
        uid, start, end = unit['unit_id'], unit['cache_start'], unit['cache_end']
        visual_start = start + self.visual_offsets.pop(uid)
        require(start <= visual_start and visual_start + VISUAL_TOKENS <= end, 'Image span escaped retiring unit')
        prefix, old_count = self.system_length, self.visual_count
        pos = prefix + old_count
        archived = deepcopy(self.archived)
        promoted = deepcopy(unit['text_spans'])
        device = cache.key_cache[0].device
        if self.policy in ('top8', 'tiered'):
            require(uid in self.ranker.scores, 'A retired frame has no visual attention scores')
        preserve, picked = self.ranker.retain_history(uid, prefix, old_count, visual_start, device)
        count = preserve - prefix + picked.size(-1)
        require(0 <= count <= HISTORY, 'History exceeded the same-budget cap')
        target = prefix + count
        suffix = torch.cat((torch.arange(pos, start, device=device),
                            *(torch.arange(s['cache_start'], s['cache_end'], device=device) for s in promoted),
                            torch.arange(end, d.get_cache_length(), device=device)))
        if picked.ndim == 2:
            indices = torch.cat((picked, suffix.expand(len(cache.key_cache), -1)), dim=1)
        else:
            indices = torch.cat((picked, suffix)).expand(len(cache.key_cache), -1)
        dst = torch.arange(preserve, preserve + indices.size(1), device=device)
        for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache, strict=True)):
            src = indices[layer]
            key_history = self.realign(key.index_select(-2, src), src, dst,
                                       d._get_rope_theta(), d._rope_inv_freq_cache)
            cache.key_cache[layer] = torch.cat((key[..., :preserve, :], key_history), dim=-2)
            cache.value_cache[layer] = torch.cat((value[..., :preserve, :], value.index_select(-2, src)), dim=-2)
        cache._seen_tokens = preserve + indices.size(1)
        d._position_offset = 0
        d._benchmark_uniform_visual_tokens = count
        for span in archived + promoted:
            span['cache_start'] = target
            target += len(span['token_ids'])
            span['cache_end'] = target
        d._system_preserve_length = target
        self.active = self.active[1:]
        self.archived = archived + promoted
        shift = target - end
        for row in self.active:
            row['cache_start'] += shift
            row['cache_end'] += shift
            for span in row['text_spans']:
                span['cache_start'] += shift
                span['cache_end'] += shift
        d._unit_history = [record for record in d._unit_history if record['unit_id'] != uid]
        require(all(n == cache._seen_tokens for n in _cache_shape(cache)), 'Compaction left divergent layer lengths')
        # Match the reference audit field while separately reporting physical
        # visual retention and the true number of slots removed from the cache.
        full, text = end - start, sum(len(s['token_ids']) for s in promoted)
        dropped = full - text + old_count - count
        d._total_dropped_tokens += dropped
        d._total_dropped_units += 1
        d._sliding_event_count += 1
        return dict(unit_id=uid, start=unit['start'], end=unit['end'], removed_full_unit_tokens=full,
                    retained_pure_text_tokens=text, dropped_media_and_control_tokens=full-text,
                    history_visual_before=old_count, history_visual_after=count, actual_dropped_tokens=dropped)

    def stats(self):
        r = self.ranker
        return dict(scoring_chunks=getattr(r,'scoring_chunks',0), ranked_frames=getattr(r,'ranked_history_frames',0),
                    level2_prunes=getattr(r,'level2_prunes',0), promotions=getattr(r,'promotions',0))

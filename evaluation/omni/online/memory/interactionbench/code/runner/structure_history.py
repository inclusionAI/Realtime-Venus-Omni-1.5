"""Keep native structure around the existing visual KV selection."""

from collections import Counter
from copy import deepcopy

import torch

from native_text_history_window import NativeTextHistoryWindow, _cache_shape
from top8_history import ScoreBatch, _active_batch
from visual_window import HISTORY, LEVEL1_FRAMES, LEVEL2_SLOTS, VISUAL_TOKENS, VisualWindow, require


LEVEL2_CHUNKS = LEVEL1_FRAMES
UNIT_STRIDE = 1 << 16
SCORE_EVERY_CHUNKS = 1
HISTORY_STRUCTURE_CHUNKS = 12


class StructureWindow(VisualWindow):
    def __init__(self, duplex, *, tiered=True, uniform=False):
        require(not (tiered and uniform), "The uniform control uses a single history tier")
        super().__init__(duplex, "tiered" if tiered else "uniform" if uniform else "top8")
        self.l1_limit = LEVEL1_FRAMES if tiered else self.ranker.history_frames
        self.n_layers = len(self.decoder.m.model.layers)
        key = self.decoder.cache.key_cache[0]
        self.visual_positions = key.new_empty((self.n_layers, 0), dtype=torch.long)
        self.visual_order = self.visual_positions
        self.markers = self.visual_positions
        self.marker_order = self.visual_positions[0]
        self.answer_positions = self.visual_positions
        self.answer_order = self.marker_order
        self.answer_history = []
        self.answer_tokens_generated = 0
        self.answer_tokens_archived_on_structure_drop = 0
        self.chunk_meta = {}
        tok = duplex.tokenizer
        self.history_action_ids = {
            duplex.listen_token_id: "<|listen|>",
            tok.convert_tokens_to_ids("<|speak|>"): "<|speak|>",
        }
        require(None not in self.history_action_ids and len(self.history_action_ids) == 2
                and tok.convert_tokens_to_ids("<|listen|>") == duplex.listen_token_id
                and tok.convert_tokens_to_ids("<|speak|>") in duplex.chunk_speak_token_ids,
                "Unexpected native LISTEN/SPEAK token binding")
        self.live_action_offsets = {}
        self.retired_history_actions = Counter()
        self.discarded_history_structure = 0
        self.source_times = []
        self.listen_orders = set()
        self.decayed_prefills = 0
        self.marker_owners = []
        self.peak_kv = self.peak_history = self.peak_structure = 0
        self.level1_chunks = self.level2_chunks = 0
        self.empty_drops = self.fifo_drops = self.l1_fifo_drops = 0
        self.observed_marker_ids = Counter()

    def _snapshot(self):
        state = super()._snapshot()
        state["history_structure_tokens"] = len(self.marker_owners)
        state["history_attached_answer_tokens"] = self.answer_order.numel()
        return state

    def _assert_layout(self):
        attached = self.answer_order.numel()
        width = self.visual_count + len(self.marker_owners) + attached
        self.system_length += width
        try:
            NativeTextHistoryWindow._assert_layout(self)
        finally:
            self.system_length -= width
        require(self.answer_positions.shape == (self.n_layers, attached)
                and attached == sum(len(span["token_ids"]) for span in self.answer_history),
                "Attached answer metadata differs from its KV rows")
        require({span["source_unit_id"] for span in self.answer_history} <= set(self.marker_owners),
                "Attached answer outlived its chunk structure")
        l2 = self.decoder._benchmark_level2_visual_tokens
        l2_limit = LEVEL2_SLOTS if self.policy == "tiered" else 0
        require(0 <= l2 <= l2_limit and 0 <= self.visual_count - l2 <= HISTORY - l2_limit,
                "History visual budgets changed")
        require(self.level1_chunks <= HISTORY_STRUCTURE_CHUNKS and self.level2_chunks <= LEVEL2_CHUNKS,
                "Structure exceeded a chunk quota")

    def after_generate(self, unit, result, native=None):
        receipt = super().after_generate(unit, result, native)
        offsets, action_offsets, cursor = [], {}, 0
        current = self.active[-1]
        unit_start = current["cache_start"]
        text_offsets = {
            i - unit_start for span in current["text_spans"]
            for i in range(span["cache_start"], span["cache_end"])
        }
        for token in receipt["native_prefill_schema"]:
            if isinstance(token, int):
                if cursor not in text_offsets:
                    offsets.append(cursor)
                    self.observed_marker_ids[token] += 1
                cursor += 1
            else:
                require(tuple(token) == ("img", VISUAL_TOKENS), "Unexpected media input")
                cursor += VISUAL_TOKENS
        for token in receipt["committed_ids"]:
            if cursor not in text_offsets:
                offsets.append(cursor)
            if token in self.special_ids:
                self.observed_marker_ids[token] += 1
            if token == self.duplex.listen_token_id:
                self.listen_orders.add(unit["unit_index"] * UNIT_STRIDE + cursor)
            if token in self.history_action_ids:
                require(cursor not in text_offsets, "Action token was classified as answer content")
                action_offsets[cursor] = token
            cursor += 1
        self.source_times.append(float(unit["start"]))
        text_count = len(text_offsets)
        require(cursor == current["cache_end"] - current["cache_start"], "Native chunk width changed")
        require(cursor == VISUAL_TOKENS + len(offsets) + text_count and cursor <= UNIT_STRIDE,
                "Could not account for the whole retired chunk")
        self.chunk_meta[unit["unit_index"]] = offsets
        self.live_action_offsets[unit["unit_index"]] = action_offsets
        self.answer_tokens_generated += len(receipt["pure_answer_token_ids"])
        receipt["attached_answer_spans"] = [
            {k: span[k] for k in ("kind", "source_unit_id", "token_ids", "proof")}
            for span in self.answer_history
        ]
        return receipt

    def _feed(self, embeds, return_logits=False):
        d = self.decoder
        uid = d._pending_unit_id
        if (self.phase != "prefill" or uid is None or (uid + 1) % SCORE_EVERY_CHUNKS or not self.active
                or embeds.ndim != 2 or embeds.size(0) != VISUAL_TOKENS + 2
                or d.get_cache_length() != self.pending["unit_cache_start"] + 1):
            return self.scored_feed(embeds, return_logits=return_logits)
        starts = torch.tensor([u["cache_start"] + self.visual_offsets[u["unit_id"]] for u in self.active],
                              device=embeds.device)
        recent = (starts[:, None] + torch.arange(VISUAL_TOKENS, device=embeds.device)).flatten()
        indices = recent.expand(self.ranker.n_layers, -1)
        if self.policy == "tiered":
            l2 = d._benchmark_level2_visual_tokens
            indices = torch.cat((indices, self.visual_positions[:, l2:]), dim=1)
        scores = torch.empty_like(indices, dtype=torch.float32)
        batch = ScoreBatch(self.ranker, indices, scores)
        mark = _active_batch.set(batch)
        try:
            result = self.scored_feed(embeds, return_logits=return_logits)
        finally:
            _active_batch.reset(mark)
        require(len(batch.seen) == self.ranker.n_layers, "Missing score from a decoder layer")
        self.ranker.update_scores([u["unit_id"] for u in self.active],
                                  scores[:, :recent.numel()].reshape(self.ranker.n_layers, -1, VISUAL_TOKENS),
                                  scores[:, recent.numel():])
        self.ranker.scoring_chunks += 1
        return result

    def _select_answer_kv(self, unit, structure_owners):
        """Keep answer rows with their surviving chunk, or promote them once."""
        uid, start = unit["unit_id"], unit["cache_start"]
        device = self.answer_positions.device
        attached, sources, order, promote = [], [], [], []

        def select(span, keys, positions):
            if span["kind"] == "answer" and span["source_unit_id"] in structure_owners:
                attached.append(span)
                sources.append(keys)
                order.append(positions)
            else:
                if span["kind"] == "answer":
                    require(uid - span["source_unit_id"] == HISTORY_STRUCTURE_CHUNKS,
                            "An answer must be archived exactly when its structure is evicted")
                promote.append((span, keys))

        offset = 0
        for span in self.answer_history:
            end = offset + len(span["token_ids"])
            select(span, self.answer_positions[:, offset:end], self.answer_order[offset:end])
            offset = end
        require(offset == self.answer_order.numel(), "Attached answer index width differs from text")
        for span in unit["text_spans"]:
            indices = torch.arange(span["cache_start"], span["cache_end"], device=device)
            select(deepcopy(span), indices.expand(self.n_layers, -1), uid * UNIT_STRIDE + indices - start)
        empty = self.answer_positions[:, :0]
        return (attached, torch.cat(sources, dim=1) if sources else empty,
                torch.cat(order) if order else self.answer_order[:0], promote)

    def _compact_one(self, unit):
        d, cache = self.decoder, self.decoder.cache
        require(self.active[0] is unit, "Structure retirement is out of order")
        uid, start, end = unit["unit_id"], unit["cache_start"], unit["cache_end"]
        device = self.visual_positions.device
        def index(n):
            return torch.arange(n, device=device)
        n_layers = self.n_layers
        visual_offset = self.visual_offsets.pop(uid)
        visual_start = start + visual_offset
        old_visual, old_markers = self.visual_count, len(self.marker_owners)
        old_answers = self.answer_order.numel()

        # The unmodified ranker sees logical [L2 visual, L1 visual, incoming visual].
        if self.policy != "uniform":
            require(uid in self.ranker.scores, "Missing score for retired frame")
        preserve, picked = self.ranker.retain_history(uid, 0, old_visual, old_visual, device)
        logical = torch.cat((index(preserve).expand(n_layers, -1), picked.expand(n_layers, -1)), dim=1)
        incoming_visual = index(VISUAL_TOKENS).expand(n_layers, -1)
        visual_src = torch.cat((self.visual_positions, visual_start + incoming_visual), dim=1).gather(1, logical)
        self.visual_order = torch.cat((self.visual_order, uid * UNIT_STRIDE + visual_offset + incoming_visual),
                                      dim=1).gather(1, logical)
        count = logical.size(1)

        offsets = self.chunk_meta.pop(uid)
        action_offsets = self.live_action_offsets.pop(uid)
        self.retired_history_actions.update(self.history_action_ids[token] for token in action_offsets.values())
        first_owner = uid - HISTORY_STRUCTURE_CHUNKS + 1
        owners = self.marker_owners + [uid] * len(offsets)
        kept = [i for i, owner in enumerate(owners) if owner >= first_owner]
        self.discarded_history_structure += len(owners) - len(kept)
        self.marker_owners = [owners[i] for i in kept]
        self.level1_chunks = len(set(self.marker_owners))
        self.listen_orders = {position for position in self.listen_orders
                              if position // UNIT_STRIDE >= first_owner}
        kept = torch.tensor(kept, dtype=torch.long, device=device)
        offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        marker_src = torch.cat((self.markers, (start + offsets).expand(n_layers, -1)), dim=1)
        marker_src = marker_src.index_select(1, kept)
        self.marker_order = torch.cat((self.marker_order, uid * UNIT_STRIDE + offsets)).index_select(0, kept)

        prefix = self.system_length
        attached, answer_src, self.answer_order, promoted = self._select_answer_kv(
            unit, set(self.marker_owners))
        history_width = count + len(self.marker_owners) + answer_src.size(1)
        history_order = torch.cat((self.visual_order, self.marker_order.expand(n_layers, -1),
                                   self.answer_order.expand(n_layers, -1)), dim=1)
        order = history_order.argsort(dim=1)
        history_src = torch.cat((visual_src, marker_src, answer_src), dim=1).gather(1, order)
        inverse = torch.empty_like(order)
        inverse.scatter_(1, order, (prefix + index(history_width)).expand(n_layers, -1))
        self.visual_positions = inverse[:, :count]
        self.markers = inverse[:, count:count + len(self.marker_owners)]
        self.answer_positions = inverse[:, count + len(self.marker_owners):]
        self.answer_history = attached

        archived = deepcopy(self.archived)
        old_cache_length = d.get_cache_length()
        old_archive_start = prefix + old_visual + old_markers + old_answers
        gather = torch.cat((history_src, torch.arange(old_archive_start, start, device=device).expand(n_layers, -1),
                            *(src for _, src in promoted),
                            torch.arange(end, old_cache_length, device=device).expand(n_layers, -1)), dim=1)
        destination = prefix + index(gather.size(1))
        for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache, strict=True)):
            src = gather[layer]
            moved_key = self.realign(key.index_select(-2, src), src, destination,
                                     d._get_rope_theta(), d._rope_inv_freq_cache)
            cache.key_cache[layer] = torch.cat((key[..., :prefix, :], moved_key), dim=-2)
            cache.value_cache[layer] = torch.cat((value[..., :prefix, :], value.index_select(-2, src)), dim=-2)

        cache._seen_tokens = prefix + gather.size(1)
        d._position_offset = 0
        d._benchmark_uniform_visual_tokens = count
        target = prefix + history_width
        newly_archived = [span for span, _ in promoted]
        for span in archived + newly_archived:
            span["cache_start"] = target
            target += len(span["token_ids"])
            span["cache_end"] = target
        d._system_preserve_length = target
        self.active = self.active[1:]
        self.archived = archived + newly_archived
        released = sum(len(span["token_ids"]) for span in newly_archived if span["kind"] == "answer")
        self.answer_tokens_archived_on_structure_drop += released
        shift = target - end
        for recent in self.active:
            recent["cache_start"] += shift
            recent["cache_end"] += shift
            for span in recent["text_spans"]:
                span["cache_start"] += shift
                span["cache_end"] += shift
        d._unit_history = [entry for entry in d._unit_history if entry["unit_id"] != uid]
        require(all(n == cache._seen_tokens for n in _cache_shape(cache)), "Divergent cache widths")
        full = end - start
        text = sum(len(span["token_ids"]) for span in unit["text_spans"])
        dropped = old_cache_length - cache._seen_tokens
        d._total_dropped_tokens += dropped
        d._total_dropped_units += 1
        d._sliding_event_count += 1
        return dict(unit_id=uid, start=unit["start"], end=unit["end"], removed_full_unit_tokens=full,
                    retained_pure_text_tokens=text, dropped_media_and_control_tokens=full-text,
                    actual_dropped_tokens=dropped, archived_answer_tokens=released)

    def observe_peak(self):
        tokens = self.decoder.get_cache_length()
        self.peak_kv = max(self.peak_kv, tokens)
        self.peak_history = max(self.peak_history, self.visual_count)
        self.peak_structure = max(self.peak_structure, len(self.marker_owners))

    def stats(self):
        require(set(self.live_action_offsets) == {unit["unit_id"] for unit in self.active},
                "Live action metadata does not match the recent units")
        owners = self.chunk_meta.keys() | set(self.marker_owners)
        require(all(order // UNIT_STRIDE in owners for order in self.listen_orders),
                "LISTEN metadata references an evicted chunk")
        require(len(owners) <= 24, "Exceeded the FIFO chunk structure budget")
        attached = self.answer_order.numel()
        archived = sum(len(span["token_ids"]) for span in self.archived if span["kind"] == "answer")
        live = sum(len(span["token_ids"]) for unit in self.active
                   for span in unit["text_spans"] if span["kind"] == "answer")
        require(archived == self.answer_tokens_archived_on_structure_drop
                and attached + archived + live == self.answer_tokens_generated,
                "An answer KV was lost or duplicated")
        stats = dict(super().stats(), structure_tokens=len(self.marker_owners),
                    discarded_history_structure_tokens=self.discarded_history_structure,
                    retired_history_listen_tokens=self.retired_history_actions["<|listen|>"],
                    retired_history_speak_tokens=self.retired_history_actions["<|speak|>"],
                    archived_answer_tokens_on_structure_drop=self.answer_tokens_archived_on_structure_drop,
                    live_answer_tokens=live, generated_answer_tokens=self.answer_tokens_generated,
                    structure_tokens_peak=self.peak_structure, l1_chunks=self.level1_chunks,
                    l2_chunks=self.level2_chunks, l1_fifo_drops=self.l1_fifo_drops, l2_empty_drops=self.empty_drops,
                    l2_fifo_drops=self.fifo_drops,
                    retained_history_listen=sum(p // UNIT_STRIDE not in self.chunk_meta for p in self.listen_orders),
                    decayed_prefills=self.decayed_prefills,
                    native_controls={self.duplex.tokenizer.convert_ids_to_tokens(i): count
                                     for i, count in self.observed_marker_ids.items()})
        return dict(stats, history_listen_seen=stats["retired_history_listen_tokens"],
                    history_listen_removed=stats["retired_history_listen_tokens"] - stats["retained_history_listen"],
                    attached_history_answer_tokens=attached, archived_history_answer_tokens=archived)

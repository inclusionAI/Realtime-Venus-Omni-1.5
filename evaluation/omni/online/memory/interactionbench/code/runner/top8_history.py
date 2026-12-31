"""Select eight visual tokens per retired frame using recent visual attention."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock

import torch

from duplex_kv_history import _shared_attention
from uniform_history import HISTORY_FRAMES, SLOTS_PER_FRAME, VISUAL_TOKENS, UniformVisualHistory


SCORE_EVERY = 4
_active_batch = ContextVar("interactionbench_top8_batch", default=None)
_dispatch_lock = Lock()


@dataclass
class ScoreBatch:
    owner: "Top8VisualHistory"
    indices: torch.Tensor
    scores: torch.Tensor
    seen: set[int] = field(default_factory=set)


def install_attention_dispatch():
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    with _dispatch_lock:
        native = ALL_ATTENTION_FUNCTIONS["sdpa"]
        if getattr(native, "_interactionbench_top8", False):
            return

        def dispatch(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
            batch = _active_batch.get()
            if batch is None or id(module) not in batch.owner.attention_ids:
                return native(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
            if dropout or module.training or query.size(0) != 1 or query.size(-2) != VISUAL_TOKENS + 2:
                raise ValueError("Top‑8 scoring requires one frozen, unsliced visual feed")
            layer = module.layer_idx
            if layer in batch.seen:
                raise ValueError("A scoring batch visited a decoder layer twice")
            output, importance = _shared_attention(query, key, value, scaling, attention_mask, 1, 1 + VISUAL_TOKENS,
                None if not hasattr(batch, 'history_weights') else batch.history_weights[layer])
            batch.scores[layer].copy_(importance.index_select(0, batch.indices if batch.indices.ndim == 1 else batch.indices[layer]).view_as(batch.scores[layer]))
            batch.seen.add(layer)
            return output, None

        dispatch._interactionbench_top8 = True
        ALL_ATTENTION_FUNCTIONS["sdpa"] = dispatch


class Top8VisualHistory(UniformVisualHistory):
    def __init__(self, duplex, recent_frames, history_frames=HISTORY_FRAMES):
        super().__init__(duplex, recent_frames, history_frames)
        llm = self.decoder.m
        if llm.training or llm.config._attn_implementation != "sdpa":
            raise ValueError("Top‑8 requires a frozen SDPA decoder")
        attentions = tuple(layer.self_attn for layer in llm.model.layers)
        self.attention_ids = {id(module) for module in attentions}
        self.n_layers = len(attentions)
        self.original_feed = self.decoder.feed
        install_attention_dispatch()
        self.decoder.feed = self.feed

    def reset(self):
        super().reset()
        self.scores = {}
        self.scoring_chunks = 0
        self.ranked_history_frames = 0
        self.first_top8_indices = None

    def level1_score_indices(self, device):
        return None

    def update_scores(self, recent_ids, scores, level1_scores):
        for index, previous_id in enumerate(recent_ids):
            if previous_id in self.scores:
                self.scores[previous_id].add_(scores[:, index])
            else:
                self.scores[previous_id] = scores[:, index].clone()

    def feed(self, embeds, return_logits=False):
        decoder = self.decoder
        unit_id = decoder._pending_unit_id
        if (unit_id is None or (unit_id + 1) % SCORE_EVERY or embeds.ndim != 2
                or embeds.size(0) != VISUAL_TOKENS + 2
                or decoder.get_cache_length() != decoder._pending_unit_start_cache_len + 1):
            return self.original_feed(embeds, return_logits=return_logits)

        # The only feed at unit offset 1 is [image_start, 64 visual slots,
        # image_end]. Scores only cover earlier, still-uncompressed visual KV.
        cursor = decoder._system_preserve_length + decoder._benchmark_uniform_visual_tokens
        recent_ids, starts = [], []
        for unit in decoder._unit_history:
            previous_id = unit["unit_id"]
            recent_ids.append(previous_id)
            starts.append(cursor + self.visual_offsets[previous_id])
            cursor += unit["length"]
        if cursor != decoder._pending_unit_start_cache_len or not recent_ids:
            raise ValueError("Visual scoring could not locate the earlier recent KV slots")

        starts = torch.tensor(starts, dtype=torch.long, device=embeds.device)
        offsets = torch.arange(VISUAL_TOKENS, device=embeds.device)
        indices = (starts[:, None] + offsets).flatten()
        recent_size = indices.numel()
        level1_indices = self.level1_score_indices(embeds.device)
        if level1_indices is not None:
            indices = torch.cat((indices, level1_indices))
        scores = torch.empty((self.n_layers, indices.numel()), device=embeds.device, dtype=torch.float32)
        batch = ScoreBatch(self, indices, scores)
        token = _active_batch.set(batch)
        try:
            result = self.original_feed(embeds, return_logits=return_logits)
        finally:
            _active_batch.reset(token)
        if len(batch.seen) != self.n_layers:
            raise ValueError("The visual scoring batch did not cover every decoder layer")
        self.update_scores(recent_ids, scores[:, :recent_size].reshape(self.n_layers, -1, VISUAL_TOKENS),
                           scores[:, recent_size:])
        self.scoring_chunks += 1
        return result

    def select_visual(self, unit_id, device):
        scores = self.scores.pop(unit_id, None)
        if scores is None:
            return super().select_visual(unit_id, device)
        chosen = scores.topk(SLOTS_PER_FRAME, dim=-1).indices.sort(dim=-1).values
        if self.first_top8_indices is None:
            self.first_top8_indices = chosen[0].tolist()
        self.ranked_history_frames += 1
        return chosen

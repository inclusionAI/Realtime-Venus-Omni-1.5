"""Opt-in visual/audio KV history for the native Realtime-Venus-Omni-1.5 duplex decoder."""

from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

import torch


_active_feed = ContextVar("duplex_history_feed", default=None)
_dispatch_lock = Lock()


@dataclass(frozen=True)
class DuplexHistoryConfig:
    recent_units: int = 60
    level1_units: int = 240
    score_every: int = 4
    level2_visual: int = 768
    level2_audio: int = 256
    uniform_visual: bool = False
    fifo_overflow: bool = False
    retain_non_media: bool = False

    def __post_init__(self):
        if min(self.recent_units, self.score_every) < 1 or self.level1_units < 0:
            raise ValueError("Duplex history windows and score interval must be positive")
        if self.level2_visual < 0 or self.level2_audio < 0 or self.level2_audio % 8:
            raise ValueError("L2 budgets must be nonnegative, with audio in groups of eight")
        if not self.level1_units and (self.level2_visual or self.level2_audio):
            raise ValueError("Pure FIFO requires both L2 budgets to be zero")

    @property
    def score_history(self):
        return bool(self.level1_units)


@dataclass(frozen=True)
class Unit:
    length: int
    visual: int = 0
    audio: int = 0
    visual_offset: int = 0
    audio_offset: int = 0


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _shared_attention(query, key, value, scale, mask, start, end):
    """Use one causal FP32 softmax for output and the media query scores."""
    _, heads, nq, dim = query.shape
    groups, nk = key.shape[1:3]
    grouped = query[0].reshape(groups, -1, dim).float()
    logits = torch.bmm(grouped, key[0].float().transpose(1, 2)).reshape(heads, nq, nk)
    logits.mul_(scale)
    if mask is None:
        positions = torch.arange(nk, device=query.device)
        logits.masked_fill_(positions[None, :] > positions[-nq:, None], -torch.inf)
    elif mask.dtype == torch.bool:
        logits.masked_fill_(~mask[0, ..., :nk], -torch.inf)
    else:
        logits.add_(mask[0, ..., :nk])
    probability = logits.softmax(-1)
    output = torch.bmm(probability.reshape(groups, -1, nk), value[0].float())
    output = output.reshape(1, heads, nq, dim).transpose(1, 2).contiguous().to(query.dtype)
    return output, probability[:, start:end].sum(dim=(0, 1)) / heads


def _install_dispatch():
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    with _dispatch_lock:
        native = ALL_ATTENTION_FUNCTIONS["sdpa"]
        if getattr(native, "_venus_duplex_history", False):
            return

        def dispatch(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
            feed = _active_feed.get()
            if feed is None or feed[1] is None or id(module) not in feed[0].attention_ids:
                return native(module, query, key, value, attention_mask, dropout=dropout,
                              scaling=scaling, **kwargs)
            history, (start, end) = feed
            if dropout or module.training or query.size(0) != 1:
                raise ValueError("Duplex history requires single-session frozen inference")
            output, scores = _shared_attention(query, key, value, scaling, attention_mask, start, end)
            history.add_scores(module.layer_idx, scores)
            return output, None

        dispatch._venus_duplex_history = True
        ALL_ATTENTION_FUNCTIONS["sdpa"] = dispatch


def _cache_layers(cache):
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    return tuple(zip(cache.key_cache, cache.value_cache, strict=True))


def _set_cache_layer(cache, layer, key, value):
    if hasattr(cache, "layers"):
        cache.layers[layer].keys = key
        cache.layers[layer].values = value
    else:
        cache.key_cache[layer] = key
        cache.value_cache[layer] = value


class DuplexKVHistory:
    """Keep canonical K and dense native KV, with media slots selected per layer."""

    def __init__(self, decoder, config):
        self.decoder = decoder
        self.config = config
        self.llm = decoder.m
        if self.llm.training or self.llm.config._attn_implementation != "sdpa":
            raise ValueError("Duplex history needs an eval-mode Qwen3 SDPA decoder")
        self.attentions = tuple(layer.self_attn for layer in self.llm.model.layers)
        self.attention_ids = {id(module) for module in self.attentions}
        self.n_layers = len(self.attentions)
        rotary = self.llm.model.rotary_emb
        if getattr(rotary, "rope_type", "default") != "default":
            raise ValueError("Duplex history needs fixed Qwen3 RoPE frequencies")
        self.rotary = rotary
        self.handles = []
        self.original_feed = decoder.feed
        self.reset()
        _install_dispatch()
        for index, attention in enumerate(self.attentions):
            self.handles.append(attention.k_norm.register_forward_hook(self._save_key(index)))
        decoder.feed = self.feed

    def reset(self):
        self.recent = deque()
        self.level1 = deque()
        self.l1_size = self.l2_size = self.completed = 0
        self.l2_visual = self.l2_audio = None
        self.keys = [[] for _ in self.attentions]
        self.scores = self.exposures = None
        self.unit_start = None
        self.media = {}
        self.pending_scores = {}
        self.query_count = self.scored_units = self.compactions = self.promotions = 0
        self.peak_slots = 0

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.decoder.feed = self.original_feed
        self.reset()

    def _save_key(self, layer):
        def save(_module, _args, normalized_keys):
            feed = _active_feed.get()
            if feed is not None and feed[0] is self:
                self.keys[layer].append(normalized_keys.detach().transpose(1, 2))
        return save

    def begin(self):
        if self.unit_start is not None:
            raise RuntimeError("Previous duplex unit is still open")
        self.unit_start = self.decoder.get_cache_length()
        self.media.clear()

    def feed(self, embeds, return_logits=False, *, media=None):
        start = self.decoder.get_cache_length()
        span = None
        if media is not None:
            kind, offset, size = media
            if (self.unit_start is None or kind not in ("visual", "audio") or kind in self.media
                    or offset < 0 or size < 1 or offset + size > len(embeds)):
                raise ValueError("Invalid duplex media span")
            self.media[kind] = (start - self.unit_start + offset, size)
            if self.config.score_history and (self.completed + 1) % self.config.score_every == 0:
                self.query_count += size
                span = (offset, offset + size)
        context = _active_feed.set((self, span))
        try:
            result = self.original_feed(embeds, return_logits=return_logits)
        except Exception:
            self.abort()
            raise
        finally:
            _active_feed.reset(context)
        self.peak_slots = max(self.peak_slots, start + len(embeds))
        return result

    def add_scores(self, layer, values):
        # Only earlier units count as observations; L2 scores stay frozen.
        begin = self.decoder._system_preserve_length + self.l2_size
        prior = values[begin:self.unit_start]
        if layer in self.pending_scores:
            self.pending_scores[layer].add_(prior)
        else:
            self.pending_scores[layer] = prior.clone()

    def _clear_pending(self):
        self.unit_start = None
        self.media.clear()
        self.pending_scores.clear()
        self.query_count = 0

    def abort(self):
        if self.unit_start is None:
            return
        target = self.unit_start
        if self.decoder.get_cache_length() > target:
            self.decoder.cache.crop(target)
        for parts in self.keys:
            missing = sum(key.size(-2) for key in parts) - target
            while missing > 0 and parts[-1].size(-2) <= missing:
                missing -= parts.pop().size(-2)
            if missing > 0:
                parts[-1] = parts[-1][..., :-missing, :].contiguous()
        self.decoder._pending_unit_id = None
        self._clear_pending()

    def _ensure_scores(self, length, device):
        prev = 0 if self.scores is None else self.scores.size(1)
        new = torch.zeros((self.n_layers, length - prev), device=device)
        if prev:
            self.scores = torch.cat((self.scores, new), dim=1)
            self.exposures = torch.cat((self.exposures, new), dim=1)
        else:
            self.scores = new
            self.exposures = torch.zeros_like(new)
        if self.query_count:
            if len(self.pending_scores) != self.n_layers:
                raise RuntimeError("A duplex scoring forward did not visit every decoder layer")
            start = self.decoder._system_preserve_length + self.l2_size
            update = torch.stack([self.pending_scores[index] for index in range(self.n_layers)])
            self.scores[:, start:self.unit_start].add_(update / self.query_count)
            self.exposures[:, start:self.unit_start].add_(1)
            self.scored_units += 1

    def _range(self, start, length):
        return torch.arange(start, start + length, device=self.scores.device).expand(self.n_layers, -1)

    def _compress(self, unit, start, importance):
        visual = self._range(start + unit.visual_offset, unit.visual)
        if unit.visual > 8:
            if self.config.uniform_visual:
                if unit.visual != 64:
                    raise ValueError("Uniform visual history expects 64 source tokens per frame")
                visual = visual[:, ::8]
            else:
                visual = visual.gather(1, importance.gather(1, visual).topk(8, dim=1).indices).sort(1).values
        audio = self._range(start + unit.audio_offset, unit.audio)
        complete = unit.audio // 4 * 4
        if unit.audio:
            scores = importance.gather(1, audio)
            winners = [audio[:, :complete].reshape(self.n_layers, -1, 4).gather(
                2, scores[:, :complete].reshape(self.n_layers, -1, 4).argmax(2, keepdim=True)).squeeze(2)]
            if complete < unit.audio:
                winners.append(audio[:, complete:].gather(1, scores[:, complete:].argmax(1, keepdim=True)))
            audio = torch.cat(winners, dim=1)
        visual_count, audio_count = visual.size(1), audio.size(1)
        if not self.config.retain_non_media:
            return torch.cat((visual, audio), dim=1), Unit(
                visual_count + audio_count, visual_count, audio_count, audio_offset=visual_count)

        # Preserve the native unit order around the compressed AV spans.
        spans = [(offset, count, kind, slots) for offset, count, kind, slots in (
            (unit.visual_offset, unit.visual, "visual", visual),
            (unit.audio_offset, unit.audio, "audio", audio),
        ) if count]
        parts, offsets = [], {}
        cursor = packed = 0
        for offset, count, kind, slots in sorted(spans, key=lambda span: span[0]):
            gap = offset - cursor
            parts.extend((self._range(start + cursor, gap), slots))
            offsets[kind] = packed + gap
            packed += gap + slots.size(1)
            cursor = offset + count
        parts.append(self._range(start + cursor, unit.length - cursor))
        keep = torch.cat(parts, dim=1)
        return keep, Unit(keep.size(1), visual_count, audio_count,
                          offsets.get("visual", 0), offsets.get("audio", 0))

    def _promote(self, unit, prefix, importance):
        start = prefix + self.l2_size
        visual = torch.cat((self.l2_visual + prefix,
                            self._range(start + unit.visual_offset, unit.visual)), dim=1)
        audio = torch.cat((self.l2_audio + prefix,
                           self._range(start + unit.audio_offset, unit.audio)), dim=1)
        if visual.size(1) > self.config.level2_visual:
            if self.config.fifo_overflow:
                visual = visual[:, visual.size(1) - self.config.level2_visual:]
            else:
                winners = importance.gather(1, visual).topk(self.config.level2_visual, dim=1).indices
                visual = visual.gather(1, winners).sort(1).values
        if audio.size(1) > self.config.level2_audio:
            complete, remaining = divmod(audio.size(1), 8)
            blocks = audio[:, :complete * 8].reshape(self.n_layers, complete, 8)
            quota = self.config.level2_audio // 8 - int(remaining > 0 and self.config.level2_audio > 0)
            if self.config.fifo_overflow:
                chosen = blocks[:, complete - quota:].flatten(1)
            else:
                scores = importance.gather(1, audio[:, :complete * 8]).reshape(self.n_layers, complete, 8).mean(-1)
                winners = scores.topk(quota, dim=1).indices.sort(1).values
                chosen = blocks.gather(1, winners[..., None].expand(-1, -1, 8)).flatten(1)
            audio = torch.cat((chosen, audio[:, complete * 8:]), dim=1) if quota < self.config.level2_audio // 8 else chosen
        candidates = torch.cat((visual, audio), dim=1)
        keep, order = candidates.sort(1)
        inverse = order.argsort(1)
        self.l2_visual = inverse[:, :visual.size(1)]
        self.l2_audio = inverse[:, visual.size(1):]
        self.l2_size = keep.size(1)
        self.promotions += 1
        return keep

    def _commit(self, indices, prefix, layers):
        # K is always rotated from the original normalized key. V is only gathered.
        new_len = indices.size(1)
        positions = torch.arange(prefix, new_len, device=indices.device)
        first = layers[0][0]
        cos, sin = self.rotary(first, positions[None])
        cos, sin = cos[:, None], sin[:, None]
        for index, (key, value) in enumerate(layers):
            parts = self.keys[index]
            canonical = torch.cat(parts, dim=-2) if len(parts) > 1 else parts[0]
            if canonical.size(-2) != key.size(-2):
                raise RuntimeError("Native KV and normalized K are out of sync")
            picked = canonical.index_select(-2, indices[index])
            suffix = picked[..., prefix:, :]
            # Match native dtype and order of operations to avoid phase drift.
            rotated = suffix * cos + _rotate_half(suffix) * sin
            new_key = torch.cat((key[..., :prefix, :], rotated), dim=-2)
            _set_cache_layer(self.decoder.cache, index, new_key, value.index_select(-2, indices[index]))
            self.keys[index] = [picked]
        if not hasattr(self.decoder.cache, "layers"):
            self.decoder.cache._seen_tokens = new_len
        if self.scores is not None:
            self.scores = self.scores.gather(1, indices)
            self.exposures = self.exposures.gather(1, indices)
        self.compactions += 1

    def finish(self):
        length = self.decoder.get_cache_length()
        if self.unit_start is None or length <= self.unit_start:
            raise RuntimeError("Cannot commit an empty duplex unit")
        layers = _cache_layers(self.decoder.cache)
        if len(layers) != self.n_layers:
            raise RuntimeError("Unexpected duplex cache layer count")
        visual_offset, visual = self.media.get("visual", (0, 0))
        audio_offset, audio = self.media.get("audio", (0, 0))
        self.recent.append(Unit(length - self.unit_start, visual, audio, visual_offset, audio_offset))
        self.completed += 1
        if self.config.score_history:
            self._ensure_scores(length, layers[0][0].device)
        self._clear_pending()
        if len(self.recent) <= self.config.recent_units:
            return
        prefix = self.decoder._system_preserve_length
        oldest = self.recent.popleft()
        if not self.config.level1_units:
            device = layers[0][0].device
            keep = torch.cat((torch.arange(prefix, device=device),
                              torch.arange(prefix + oldest.length, length, device=device)))
            self._commit(keep.expand(self.n_layers, -1), prefix, layers)
            return
        if self.l2_visual is None:
            self.l2_visual = self.l2_audio = self._range(0, 0)
        l1_end = prefix + self.l2_size + self.l1_size
        importance = self.scores / self.exposures.clamp_min(1)
        keep, compressed = self._compress(oldest, l1_end, importance)
        self.level1.append(compressed)
        self.l1_size += compressed.length
        l1_start = prefix + self.l2_size
        l2 = self._range(prefix, self.l2_size)
        if len(self.level1) > self.config.level1_units:
            promote = self.level1.popleft()
            l1_start += promote.length
            self.l1_size -= promote.length
            l2 = self._promote(promote, prefix, importance)
        recent = l1_end + oldest.length
        indices = torch.cat((self._range(0, prefix), l2, self._range(l1_start, l1_end - l1_start),
                             keep, self._range(recent, length - recent)), dim=1)
        self._commit(indices, prefix, layers)

    def stats(self):
        return dict(units=self.completed, scored_units=self.scored_units, compactions=self.compactions,
                    promotions=self.promotions, recent_units=len(self.recent),
                    level1_visual=sum(unit.visual for unit in self.level1),
                    level1_audio=sum(unit.audio for unit in self.level1),
                    level1_non_media=sum(unit.length - unit.visual - unit.audio for unit in self.level1),
                    level2_visual=0 if self.l2_visual is None else self.l2_visual.size(1),
                    level2_audio=0 if self.l2_audio is None else self.l2_audio.size(1),
                    current_kv=self.decoder.get_cache_length(), peak_kv=self.peak_slots)

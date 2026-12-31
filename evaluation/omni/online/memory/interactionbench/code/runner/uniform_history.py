"""Uniform visual history inside the native duplex context window."""

from importlib import import_module

import torch


VISUAL_TOKENS = 64
STRIDE = 8
SLOTS_PER_FRAME = VISUAL_TOKENS // STRIDE
HISTORY_FRAMES = 112


class UniformVisualHistory:
    def __init__(self, duplex, recent_frames, history_frames=HISTORY_FRAMES, slots_per_frame=SLOTS_PER_FRAME):
        self.duplex = duplex
        self.decoder = duplex.decoder
        self.recent_frames = recent_frames
        self.history_frames = history_frames
        self.slots_per_frame = slots_per_frame
        self.rebuild_previous = self.decoder._rebuild_cache_with_previous
        self.realign = import_module(type(self.decoder).__module__).realign_rotary_suffix
        self.decoder._rebuild_cache_with_previous = self.rebuild
        self.reset()

    def reset(self):
        self.decoder._benchmark_uniform_visual_tokens = 0
        self.visual_offsets = {}
        self.retiring = None
        self.previous_tokens = ()

    def wrap(self, prefill):
        def prefill_with_history(*args, **kwargs):
            units = self.decoder._unit_history
            if len(units) == self.recent_frames:
                self.retiring = units[0]
            try:
                result = prefill(*args, **kwargs)
                if self.retiring is not None:
                    raise RuntimeError("Native context window did not move an old unit to history")
            finally:
                self.retiring = None
            if result["success"]:
                self.record_visual_span()
            return result

        return prefill_with_history

    def record_visual_span(self):
        # The native prefill trace expands only the image placeholders into a
        # multi-token span. Other entries each occupy a single KV position.
        image_offset = None
        cursor = 0
        for entry in self.duplex._current_unit_prefill_tokens:
            if isinstance(entry, tuple):
                if entry != ("img", VISUAL_TOKENS) or image_offset is not None:
                    raise ValueError("Expected one unsliced frame with 64 visual KV per unit")
                image_offset = cursor
                cursor += VISUAL_TOKENS
            else:
                cursor += 1
        unit_id = self.decoder._pending_unit_id
        if image_offset is None or unit_id is None or unit_id in self.visual_offsets:
            raise ValueError("Missing unambiguous visual span in the current unit")
        if self.decoder._pending_unit_start_cache_len + cursor != self.decoder.get_cache_length():
            raise ValueError("Visual span trace differs from native prefill KV")
        self.visual_offsets[unit_id] = image_offset

    def select_visual(self, unit_id, device):
        return torch.arange(0, VISUAL_TOKENS, VISUAL_TOKENS // self.slots_per_frame, device=device)

    @property
    def history_capacity(self):
        return self.history_frames * self.slots_per_frame

    def retain_history(self, unit_id, prefix, old_count, visual_start, device):
        picked = visual_start + self.select_visual(unit_id, device)
        if old_count < self.history_capacity:
            return prefix + old_count, picked
        retained = torch.arange(prefix + self.slots_per_frame, prefix + old_count, device=device)
        if picked.ndim == 2:
            retained = retained.expand(picked.size(0), -1)
        return prefix, torch.cat((retained, picked), dim=-1)

    def rebuild(self, previous_tokens, units_to_keep_len=None):
        if self.retiring is None:
            return self.rebuild_previous(previous_tokens, units_to_keep_len)
        decoder = self.decoder
        if decoder._position_offset != 0 or units_to_keep_len is not None:
            raise ValueError("Expected a native, densely indexed context-window eviction")
        oldest = self.retiring
        unit_id, length = oldest["unit_id"], oldest["length"]
        if any(unit["unit_id"] == unit_id for unit in decoder._unit_history):
            raise ValueError("The outgoing unit still appears in the native recent window")
        offset = self.visual_offsets.pop(unit_id)
        if offset + VISUAL_TOKENS > length:
            raise ValueError("Outgoing visual span is outside its unit")

        prefix = decoder._system_preserve_length
        old_count = decoder._benchmark_uniform_visual_tokens
        oldest_start = prefix + old_count
        recent_start = oldest_start + length
        recent_len = sum(unit["length"] for unit in decoder._unit_history)
        total = recent_start + recent_len
        cache = decoder.cache
        if total != decoder.get_cache_length() or not 0 <= old_count <= self.history_capacity:
            raise ValueError("Native KV is out of sync with compressed and recent windows")

        device = cache.key_cache[0].device
        preserve, selected = self.retain_history(unit_id, prefix, old_count, oldest_start + offset, device)
        new_count = preserve - prefix + selected.size(-1)
        if new_count > self.history_capacity:
            raise ValueError("Retired visual KV exceeded the history budget")
        recent = torch.arange(recent_start, total, device=device)
        if selected.ndim == 1:
            indices = [torch.cat((selected, recent))] * len(cache.key_cache)
        else:
            indices = torch.cat((selected, recent.expand(len(cache.key_cache), -1)), dim=1)
        positions = torch.arange(preserve, preserve + indices[0].numel(), device=device)
        for layer, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache, strict=True)):
            suffix = indices[layer]
            dense_key = self.realign(key.index_select(-2, suffix), suffix, positions,
                                     decoder._get_rope_theta(), decoder._rope_inv_freq_cache)
            cache.key_cache[layer] = torch.cat((key[..., :preserve, :], dense_key), dim=-2)
            cache.value_cache[layer] = torch.cat((value[..., :preserve, :], value.index_select(-2, suffix)), dim=-2)
        cache._seen_tokens = preserve + positions.numel()
        decoder._benchmark_uniform_visual_tokens = new_count
        self.retiring = None

        # Keep the native 500-token assistant context. If its contents changed,
        # pass the entire retained suffix through the native prefix rebuild.
        tokens = tuple(previous_tokens)
        if tokens != self.previous_tokens:
            if not self.rebuild_previous(previous_tokens, new_count + recent_len):
                raise RuntimeError("Could not update the native previous-text prefix")
            self.previous_tokens = tokens
        if decoder.get_cache_length() != decoder._system_preserve_length + new_count + recent_len:
            raise ValueError("Unexpected dense KV length after building uniform history")
        return True

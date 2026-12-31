"""OmniVideoBench Memory native-duplex evaluation with restricted option logits."""

import argparse
import inspect
import json
import math
import textwrap
import time
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoProcessor, DynamicCache

from duplex_history import DuplexHistoryConfig, DuplexKVHistory, _cache_layers
from memory_media import decode_audio, iter_frames_before
from turn_eos import enable_turn_eos_chunk_close
from venus_cache import install_cache_compatibility
from venus_merged import checkpoint_directory, init_merged_duplex, load_merged_checkpoint


FPS = 2
VISUAL = 64
SYSTEM = 'Streaming Omni Conversation.\nStreaming unit duration: 500 ms.'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def audio_group_winners(scores, slots, size):
    winners = []
    for group in slots.split(4):
        if group.numel():
            count = (group.numel() * size + 3) // 4
            winners.append(group[scores.index_select(1, group).topk(count, dim=1).indices])
    return winners


def assign_history(tier, fresh, picked, scores, first_count, second_count, first_cap, second_cap,
                   second_block=1):
    first = tier.eq(1) | picked
    second = tier.eq(2)
    spill = max(0, first_count - first_cap)
    if spill:
        length = tier.size(1)
        positions = torch.arange(length, device=tier.device).expand_as(tier)
        moves = positions.masked_fill(~first, length).topk(spill, dim=1, largest=False).indices
        second.scatter_(1, moves, True)
        first.scatter_(1, moves, False)
    second_count += spill
    retained_second = min(second_count, second_cap)
    remove = second | (fresh & ~first)
    if retained_second:
        if second_block == 1:
            winners = scores.masked_fill(~second, -torch.inf).topk(retained_second, dim=1).indices
        else:
            positions = torch.arange(tier.size(1), device=tier.device).expand_as(tier)
            chronology = positions.masked_fill(~second, tier.size(1)).topk(
                second_count, dim=1, largest=False, sorted=True).values
            blocks, tail_size = divmod(second_count, second_block)
            full = blocks * second_block
            carry = chronology[:, full:]
            if tail_size > second_cap:
                carry = carry[:, tail_size - second_cap:]
            quota = min(blocks, (second_cap - carry.size(1)) // second_block)
            if quota:
                chunk_indices = chronology[:, :full].reshape(tier.size(0), blocks, second_block)
                block_scores = scores.gather(1, chronology[:, :full]).reshape_as(chunk_indices).mean(2)
                chosen = block_scores.topk(quota, dim=1).indices
                full_winners = chunk_indices.gather(1, chosen[:, :, None].expand(-1, -1, second_block))
                winners = torch.cat((full_winners.flatten(1), carry), dim=1)
            else:
                winners = carry
            retained_second = winners.size(1)
        remove.scatter_(1, winners, False)
    new_tier = first.to(tier.dtype) + 2 * (second & ~remove).to(tier.dtype)
    counts = (first_count - spill, retained_second)
    return new_tier, remove, counts


class MatchedHistory(DuplexKVHistory):
    def __init__(self, decoder, memory, freeze_level2_scores, live_seconds, fifo_seconds):
        self.memory = memory
        self.live_units = live_seconds * FPS
        self.fifo_units = fifo_seconds * FPS
        self.tier_visual = (self.fifo_units - self.live_units) * VISUAL // 2
        self.freeze_level2_scores = freeze_level2_scores
        self.frozen_update_chunks = 0
        config = DuplexHistoryConfig(recent_units=self.live_units if memory else self.fifo_units,
                                     level1_units=int(memory), score_every=1,
                                     level2_visual=0, level2_audio=0)
        super().__init__(decoder, config)
        self.unit_ids = None
        self.audio_widths = []
        self.control_widths = []
        self.visual_counts = self.audio_counts = (0, 0)

    def update_scores(self, length, device):
        previous_scores = self.scores
        previous_exposures = self.exposures
        self._ensure_scores(length, device)
        frozen_slots = self.visual_counts[1] + self.audio_counts[1]
        if not self.freeze_level2_scores or not frozen_slots:
            return

        # Tier metadata follows the same per-layer gather as scores and exposures.
        frozen = self.visual_tiers.eq(2) | self.audio_tiers.eq(2)
        scores = self.scores[:, :self.unit_start]
        exposures = self.exposures[:, :self.unit_start]
        scores.copy_(torch.where(frozen, previous_scores, scores))
        exposures.copy_(torch.where(frozen, previous_exposures, exposures))
        if self.frozen_update_chunks == 0:
            assert bool(frozen.sum(1).eq(frozen_slots).all())
            assert torch.equal(scores[frozen], previous_scores[frozen])
            assert torch.equal(exposures[frozen], previous_exposures[frozen])
        self.frozen_update_chunks += 1

    def finish(self):
        length = self.decoder.get_cache_length()
        prefix = self.decoder._system_preserve_length
        layers = _cache_layers(self.decoder.cache)
        device = layers[0][0].device
        start = self.unit_start
        visual_offset, visual_count = self.media['visual']
        audio_offset, audio_count = self.media['audio']
        assert visual_count == VISUAL and audio_count > 0 and start >= prefix
        if self.memory:
            self.update_scores(length, device)
        if self.unit_ids is None:
            assert start == prefix
            shape = (self.n_layers, prefix)
            self.unit_ids = torch.full(shape, -1, dtype=torch.long, device=device)
            self.visual_ids = self.unit_ids.clone()
            self.audio_ids = self.unit_ids.clone()
            self.visual_tiers = torch.zeros(shape, dtype=torch.int8, device=device)
            self.audio_tiers = torch.zeros_like(self.visual_tiers)
        assert self.unit_ids.size(1) == start

        index = self.completed
        shape = (self.n_layers, length - start)
        incoming = self.unit_ids.new_full(shape, index)
        visual = self.unit_ids.new_full(shape, -1)
        sound = self.unit_ids.new_full(shape, -1)
        visual[:, visual_offset:visual_offset + visual_count] = index
        sound[:, audio_offset:audio_offset + audio_count] = index
        self.unit_ids = torch.cat((self.unit_ids, incoming), dim=1)
        self.visual_ids = torch.cat((self.visual_ids, visual), dim=1)
        self.audio_ids = torch.cat((self.audio_ids, sound), dim=1)
        if self.memory:
            pad = self.visual_tiers.new_zeros(shape)
            self.visual_tiers = torch.cat((self.visual_tiers, pad), dim=1)
            self.audio_tiers = torch.cat((self.audio_tiers, pad), dim=1)
        self.audio_widths.append(audio_count)
        self.control_widths.append(length - start - visual_count - audio_count)
        self.completed += 1
        self._clear_pending()

        outgoing = index - self.config.recent_units
        if outgoing < 0:
            return
        if self.memory:
            keep = self.retain(outgoing)
        else:
            keep = self.unit_ids.ne(outgoing)
        counts = keep.sum(1)
        assert torch.equal(counts, counts[0].expand_as(counts))
        positions = torch.arange(length, device=device).expand_as(keep)
        chosen = positions.masked_fill(~keep, length).sort(1).values[:, :int(counts[0])]
        self._commit(chosen, prefix, layers)
        self.unit_ids = self.unit_ids.gather(1, chosen)
        self.visual_ids = self.visual_ids.gather(1, chosen)
        self.audio_ids = self.audio_ids.gather(1, chosen)
        if self.memory:
            self.visual_tiers = self.visual_tiers.gather(1, chosen)
            self.audio_tiers = self.audio_tiers.gather(1, chosen)

    def retain(self, outgoing):
        scores = self.scores / self.exposures.clamp_min(1)
        visual = self.visual_ids.eq(outgoing)
        sound = self.audio_ids.eq(outgoing)
        v_winners = scores.masked_fill(~visual, -torch.inf).topk(8, dim=1).indices
        v_picked = torch.zeros_like(visual).scatter_(1, v_winners, True)
        audio_slots = sound[0].nonzero().flatten()
        assert audio_slots.numel() == self.audio_widths[outgoing] and bool(sound[:, audio_slots].all())
        a_winners = torch.cat(audio_group_winners(scores, audio_slots, 1), dim=1)
        a_picked = torch.zeros_like(sound).scatter_(1, a_winners, True)
        self.visual_tiers, v_remove, self.visual_counts = assign_history(
            self.visual_tiers, visual, v_picked, scores, self.visual_counts[0] + 8,
            self.visual_counts[1], self.tier_visual, self.tier_visual)
        audio_budget = sum(self.audio_widths[-self.fifo_units:-self.live_units])
        a_first = audio_budget // 2
        self.audio_tiers, a_remove, self.audio_counts = assign_history(
            self.audio_tiers, sound, a_picked, scores, self.audio_counts[0] + a_winners.size(1),
            self.audio_counts[1], a_first, audio_budget - a_first, second_block=8)
        oldest_structure = self.completed - self.fifo_units
        controls = (self.unit_ids.ge(0) & self.unit_ids.lt(oldest_structure)
                    & self.visual_ids.lt(0) & self.audio_ids.lt(0))
        return ~(v_remove | a_remove | controls)

    def audit(self):
        window = self.config.recent_units
        oldest = max(self.completed - window, 0)
        reports = []
        for slots, counts, recent in (
            (self.visual_ids, self.visual_counts, min(window, self.completed) * VISUAL),
            (self.audio_ids, self.audio_counts, sum(self.audio_widths[-window:])),
        ):
            assert bool(slots.ge(oldest).sum(1).eq(recent).all())
            assert bool(slots.ge(0).sum(1).eq(recent + sum(counts)).all())
            reports.append([recent, *counts])
        oldest_structure = max(self.completed - self.fifo_units, 0)
        controls = self.unit_ids.ge(0) & self.visual_ids.lt(0) & self.audio_ids.lt(0)
        assert not bool((controls & self.unit_ids.lt(oldest_structure)).any())
        structure_chunks = self.completed - oldest_structure
        structure_counts = torch.stack([
            (controls & self.unit_ids.eq(unit)).sum(1)
            for unit in range(oldest_structure, self.completed)
        ], dim=1)
        expected_controls = structure_counts.new_tensor(self.control_widths[oldest_structure:])
        assert bool(expected_controls.gt(0).all() and structure_counts.eq(expected_controls).all())
        if self.memory:
            # The first scoring forward has an empty slice of earlier media.
            assert self.scored_units == self.completed
            assert sum(self.audio_counts) <= sum(self.audio_widths[-self.fifo_units:-self.live_units])
        return dict(chunks=self.completed, visual=reports[0], audio=reports[1],
                    recent_units=window, fifo_budget_units=self.fifo_units,
                    structure_chunks=structure_chunks,
                    history_structure_chunks=max(0, structure_chunks - window),
                    structure_tokens=sum(self.control_widths[oldest_structure:]),
                    native_audio_widths=self.audio_widths, scored_chunks=max(self.scored_units - 1, 0),
                    freeze_level2_scores=self.freeze_level2_scores,
                    frozen_update_chunks=self.frozen_update_chunks,
                    peak_kv=self.peak_slots, observation_kv=self.decoder.get_cache_length())


def enable_media_spans(duplex):
    original = inspect.unwrap(duplex.streaming_prefill)
    source = textwrap.dedent(inspect.getsource(original))
    for old, new, count in (
        ('self.decoder.feed(all_embeds_to_feed)\n',
         'self.decoder.feed(all_embeds_to_feed, media=("visual", 1, len(all_embeds_to_feed) - 2))\n', 1),
        ('self.decoder.feed(all_embeds_to_feed, return_logits=True)',
         'self.decoder.feed(all_embeds_to_feed, return_logits=True, media=("visual", 1, len(all_embeds_to_feed) - 2))', 1),
        ('self.decoder.feed(audio_embeds, return_logits=True)',
         'self.decoder.feed(audio_embeds, return_logits=True, media=("audio", 0, len(audio_embeds)))', 2),
    ):
        if source.count(old) != count:
            raise ValueError('Native model media-feed implementation differs from the chosen revision')
        source = source.replace(old, new)
    namespace = dict(original.__globals__)
    exec(compile(source, inspect.getsourcefile(original) + ':ovb_duplex_media_spans', 'exec'), namespace)
    duplex.streaming_prefill = types.MethodType(namespace[original.__name__], duplex)


def score_options(duplex, snapshot, question):
    decoder = duplex.decoder
    decoder.cache = DynamicCache.from_legacy_cache(snapshot)
    decoder.context = ''
    decoder.generated_tokens = []
    decoder.generated_special_tokens = []
    decoder._unit_history = []
    decoder._pending_unit_id = None
    duplex.force_listen_count = 0
    duplex.current_turn_ended = True
    duplex.res_ids = []
    duplex.total_hidden = []
    duplex.total_ids = []
    status = duplex.streaming_prefill(text_list=[question['prompt']])
    assert status['success'] and duplex.pending_logits is not None
    options = [duplex.tokenizer.encode(x, add_special_tokens=False) for x in 'ABCD']
    assert all(len(x) == 1 for x in options)
    option_ids = [x[0] for x in options]
    decode = decoder.decode
    forced = int(duplex.pending_logits.argmax()) != duplex.speak_token_id
    calls = 0
    first_logits = answer_logits = None

    def choose(logits, **kwargs):
        nonlocal calls, first_logits, answer_logits
        calls += 1
        if calls == 1:
            return torch.tensor([duplex.speak_token_id], device=duplex.device)
        selected = decode(logits, **kwargs)
        scores = logits.reshape(-1)[option_ids].float()
        if first_logits is None:
            first_logits = scores
        if answer_logits is None and int(selected) not in decoder._all_special_ids:
            answer_logits = scores
        return selected

    with patch.object(decoder, 'decode', choose):
        duplex.streaming_generate(decode_mode='greedy', max_new_speak_tokens_per_chunk=24)
    committed = list(duplex.total_ids)
    assert committed[0] == duplex.speak_token_id
    scores = first_logits if answer_logits is None else answer_logits
    assert scores is not None and bool(torch.isfinite(scores).all())
    return dict(id=question['id'], gold=question['gold'], subset=question['subset'],
                audio_type=question['audio_type'],
                restricted='ABCD'[int(scores.argmax())], logits=scores.cpu().tolist(),
                forced_speak=forced, logits_fallback=answer_logits is None)


def observation(merged, entry, frames, waveform, live_seconds, budget_seconds):
    count = len(frames)
    model = merged.thinker
    duplex = init_merged_duplex(merged, device='cuda:0', generate_audio=False, chunk_ms=500,
                                 first_chunk_ms=535, sliding_window_mode='off', force_listen_count=count,
                                 configure_prefill=enable_media_spans)
    history = MatchedHistory(duplex.decoder, True, True, live_seconds, budget_seconds)
    enable_turn_eos_chunk_close(duplex)
    try:
        model.audio_past_key_values = None
        duplex.prepare(prefix_system_prompt=SYSTEM)
        cursor = 0
        whisper_history_inputs = 0
        for image in frames:
            need = duplex.processor.get_streaming_chunk_size() - len(duplex.audio_buffer)
            assert need > 0
            waveform_chunk = waveform[cursor:cursor + need]
            if waveform_chunk.size < need:
                waveform_chunk = np.pad(waveform_chunk, (0, need - waveform_chunk.size))
            cursor += need
            history.begin()
            cache = model.audio_past_key_values
            if cache is not None:
                whisper_history_inputs += 1
            status = duplex.streaming_prefill(audio_waveform=waveform_chunk, frame_list=[image],
                                              max_slice_nums=1, batch_vision_feed=True)
            if not status['success'] or duplex.pending_logits is None:
                raise RuntimeError(f'Duplex AV prefill failed: {status}')
            result = duplex.streaming_generate(decode_mode='greedy', max_new_speak_tokens_per_chunk=24)
            assert result['is_listen'] and not result['text']
            history.finish()
        audit = history.audit()
        audit['audio_frontend'] = 'native_whisper'
        audit['whisper_history_inputs'] = whisper_history_inputs
        assert count <= 1 or whisper_history_inputs > 0
        snapshot = _cache_layers(duplex.decoder.cache)
        history.close()
        return dict(audit=audit, predictions=[score_options(duplex, snapshot, q) for q in entry['qa']])
    finally:
        history.close()
        duplex.set_session_stop()
        duplex.decoder.reset()


@torch.inference_mode()
def worker(args):
    if not hasattr(DynamicCache(), 'key_cache'):
        install_cache_compatibility()
    configuration = json.loads((args.root / 'RUN_CONFIG.json').read_bytes())
    manifest = json.loads(Path(configuration['cohort']).read_bytes())
    lanes = args.lane or [0]
    cases = manifest['smoke'] if args.mode == 'smoke' else [
        key for lane in lanes for key in manifest['assignments'][lane]
    ]
    output = args.output / ('smoke' if args.mode == 'smoke' else 'logits')
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    checkpoint = checkpoint_directory(configuration['checkpoint'])
    merged = load_merged_checkpoint(checkpoint, with_talker=False)
    model = merged.thinker.cuda()
    model.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=True)
    print('MODEL_READY', lanes, len(cases), flush=True)
    for key in cases:
        path = output/(key + '.json')
        if path.is_file():
            continue
        entry = manifest['entries'][key]
        media = entry['path']
        duration = entry['seconds']
        print('VIDEO_STARTED', key, round(duration, 2), flush=True)
        wave = decode_audio(media, duration)
        lead = round(entry['audio_offset']*16000)
        if lead > 0:
            wave = np.pad(wave, (lead, 0))
        elif lead < 0:
            wave = wave[-lead:]
        wave = wave[:math.ceil(duration*16000)]
        frames = list(iter_frames_before(media, [i/FPS for i in range(math.ceil(FPS*duration))]))
        begin = time.monotonic()
        result = observation(merged, entry, frames, wave, configuration['live_seconds'],
                             configuration['budget_seconds'])
        save(path, dict(video=key, duration=duration, elapsed_s=time.monotonic() - begin, **result))
        print('VIDEO_DONE', key, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'worker'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lane', type=int, action='append')
    args = parser.parse_args()
    worker(args)


if __name__ == '__main__':
    main()

"""Retain overflow visual KV on every layer using attention accumulated before promotion."""

import torch

from top8_history import SCORE_EVERY, Top8VisualHistory
from uniform_history import SLOTS_PER_FRAME


LEVEL1_FRAMES = 48
LEVEL2_SLOTS = 384


class TieredVisualHistory(Top8VisualHistory):
    def __init__(self, duplex, recent_frames):
        super().__init__(duplex, recent_frames, LEVEL1_FRAMES)

    @property
    def history_capacity(self):
        return LEVEL1_FRAMES * SLOTS_PER_FRAME + LEVEL2_SLOTS

    def reset(self):
        super().reset()
        self.exposures = {}
        self.level1_sum = None
        self.level1_exposures = None
        self.level2_scores = None
        self.promotions = 0
        self.level2_prunes = 0
        self.decoder._benchmark_level2_visual_tokens = 0

    def level1_score_indices(self, device):
        prefix = self.decoder._system_preserve_length
        history = self.decoder._benchmark_uniform_visual_tokens
        level2 = self.decoder._benchmark_level2_visual_tokens
        return torch.arange(prefix + level2, prefix + history, device=device)

    def update_scores(self, recent_ids, scores, level1_scores):
        super().update_scores(recent_ids, scores, level1_scores)
        for unit_id in recent_ids:
            self.exposures[unit_id] = self.exposures.get(unit_id, 0) + 1
        if level1_scores.size(1):
            self.level1_sum.add_(level1_scores)
            self.level1_exposures.add_(1)

    def retain_history(self, unit_id, prefix, old_count, visual_start, device):
        count = self.decoder._benchmark_level2_visual_tokens
        old_level1 = old_count - count
        summed = self.scores[unit_id]
        exposures = self.exposures.pop(unit_id)
        picked = self.select_visual(unit_id, device)
        new_sum = summed.gather(1, picked)
        new_exposures = torch.full((SLOTS_PER_FRAME,), exposures, device=device, dtype=torch.float32)
        if self.level1_sum is None:
            self.level1_sum = new_sum[:, :0]
            self.level1_exposures = new_exposures[:0]
            self.level2_scores = new_sum[:, :0]
        if old_level1 < LEVEL1_FRAMES * SLOTS_PER_FRAME:
            self.level1_sum = torch.cat((self.level1_sum, new_sum), dim=1)
            self.level1_exposures = torch.cat((self.level1_exposures, new_exposures))
            return prefix + old_count, visual_start + picked

        # The oldest eight L1 slots are contiguous after L2 at every layer.
        promoted = self.level1_sum[:, :SLOTS_PER_FRAME] / self.level1_exposures[:SLOTS_PER_FRAME].clamp_min(1)
        self.level2_scores = torch.cat((self.level2_scores, promoted), dim=1)
        level2 = torch.arange(prefix, prefix + count + SLOTS_PER_FRAME, device=device).expand_as(self.level2_scores)
        self.promotions += 1
        if self.level2_scores.size(1) > LEVEL2_SLOTS:
            if (self.promotions - 1) % SCORE_EVERY:
                raise ValueError("Second-level reserve was exhausted before batch maintenance")
            # Reserve the next three admissions inside the hard cap. The
            # provisional slots remain readable and enter the next ranking.
            keep = LEVEL2_SLOTS - (SCORE_EVERY - 1) * SLOTS_PER_FRAME
            winners = self.level2_scores.topk(keep, dim=1).indices.sort(dim=1).values
            self.level2_scores = self.level2_scores.gather(1, winners)
            level2 = level2.gather(1, winners)
            self.level2_prunes += 1
        self.decoder._benchmark_level2_visual_tokens = level2.size(1)
        self.level1_sum = torch.cat((self.level1_sum[:, SLOTS_PER_FRAME:], new_sum), dim=1)
        self.level1_exposures = torch.cat((self.level1_exposures[SLOTS_PER_FRAME:], new_exposures))
        recent_level1 = torch.arange(prefix + count + SLOTS_PER_FRAME, prefix + old_count, device=device)
        keep = torch.cat((level2, recent_level1.expand(picked.size(0), -1), visual_start + picked), dim=1)
        return prefix, keep

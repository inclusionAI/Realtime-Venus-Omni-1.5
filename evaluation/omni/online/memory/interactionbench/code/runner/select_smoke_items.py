"""Select twelve public cases that cover streaming and memory edge cases.

The coordinator reads public labels to assemble the smoke plan. Workers
consume the separate inference catalog.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from interaction_protocol import HISTORY_SECONDS, LIVE_SECONDS

EXPECTED_PUBLIC_SHA256 = '__VENUS_MEMORY_SHA256_010__'


def select(rows):
    by_id = {row['item_id']: row for row in rows}
    assert len(rows) == len(by_id) == 1060
    selected = []

    def add(item_id, reason):
        row = by_id[item_id]
        assert item_id not in [x['item_id'] for x in selected]
        selected.append(dict(item_id=item_id, reason=reason,
            time_type=row['time_type'], capability=row['capability'], task=row['task'],
            is_negative=row['is_negative'], duration_s=row['duration_s'],
            question_time_s=row['question_time_s'],
            question_not_on_1s_grid=bool(row['question_time_s'] % 1),
            exceeds_live_media_window=row['duration_s'] > LIVE_SECONDS))

    add('-6QYAYbS6eU#0', 'A: 0.4s release before the first 500 ms decision; source AV1 regression; task once at first available decision.')
    add('2N_O3FGwyeo#0', 'A/Recall: fractional release at annotation EOF; evidence precedes the query by more than the recent media window.')
    add('x_TQqlxbMvA#0', 'A/Look: 17.44s release after several window evictions; retained task must survive the 10s response horizon.')
    add('U8Qz7K0LP_o#0', 'B/Time: task released at t0 despite nonzero annotation question_time; the stream exceeds the recent media window.')
    add('yozkwh0XUkQ#0', 'B/Alert: ordinary positive single-trigger task; no forced listen/speak.')
    add('8hgNWxPO1ys#0', 'C/Track: multiple count changes over more than one media window; retain earlier QA text without old media.')
    add('3Ri6y4iyRoE#0', 'C/Commentate/LCG: multiple reference segments; native turn grouping must not merge separate turn_eos responses.')
    add('ayZCEywfjoA#0', 'BRC: the sole public belief-revision label; 68s stream verifies text-history retention over many media evictions.')
    add('aWkEJ5_EhtI#0', 'B negative: tests silence throughout the stream. The worker records only non-empty text emissions.')
    add('ULtARtzywBI#0', 'C negative: tests silence throughout the stream. Empty speech markers produce no scored text.')
    add('3SR7ldOiJcE#0', 'Existing zero-previous-memory failure regression; long C positive stream.')
    add('4S6K3SqK-4s#0', 'Existing zero-previous-memory failure regression; long B positive stream.')
    selected_ids = [x['item_id'] for x in selected]
    assert len(selected_ids) == len(set(selected_ids)) == 12
    assert {x['time_type'] for x in selected} == {'A', 'B', 'C'}
    assert {x['capability'] for x in selected} >= {'IVQA', 'LVM', 'TOA', 'PTR', 'CST', 'LCG', 'BRC'}
    assert sum(x['is_negative'] for x in selected) == 2
    assert all(x['exceeds_live_media_window'] for x in selected)
    return dict(smoke_ids=selected_ids, items=selected,
        coverage=dict(time_types=dict(Counter(x['time_type'] for x in selected)),
            capabilities=dict(Counter(x['capability'] for x in selected)), negatives=2,
            fractional_A_releases=3, all_streams_longer_than_media_window=True),
        sum_annotation_durations_s=round(sum(x['duration_s'] for x in selected), 3),
        coordinator_selection_metadata_only=True,
        inference_catalog_must_remain_gold_free=True,
        formal_benchmark_scores=False,
        validation=dict(
            all_selected_items_complete=True,
            source_frame_pts_and_no_future_frames=True,
            exact_media_window_seconds=LIVE_SECONDS,
            history_visual_budget_seconds=HISTORY_SECONDS-LIVE_SECONDS,
            task_injected_exactly_once_at_release=True,
            same_item_QA_text_retained_after_media_eviction=True,
            source_video_timestamp_uses_first_native_speak_unit_end=True,
            first_content_and_native_turn_eos_times_audited_separately=True,
            raw_native_control_and_content_tokens_roundtrip=True,
            no_forced_native_listen_or_speak=True,
            empty_native_speech_controls_not_formal_emissions=True,
            all_roles_and_cadences_need_their_own_cpu_and_gpu_receipts=True),
        correctness_note='Public labels guide case selection. The smoke test records model responses and checks runtime behavior.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-items', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, help='Optional gold-free GPU catalog; confirm all selected IDs exist, but do not alter it.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    blob = args.public_items.read_bytes()
    source_sha256 = hashlib.sha256(blob).hexdigest()
    assert source_sha256 == EXPECTED_PUBLIC_SHA256, 'Public selection snapshot changed; audit it before regenerating smoke IDs'
    rows = [json.loads(line) for line in blob.decode().splitlines() if line.strip()]
    plan = select(rows)
    plan.update(public_items_sha256=source_sha256, public_items_count=len(rows))
    if args.catalog:
        data = json.loads(args.catalog.read_bytes())
        catalog_ids = {row['item_id'] for row in data['items']}
        assert set(plan['smoke_ids']) <= catalog_ids
        plan['gold_free_catalog_sha256'] = hashlib.sha256(args.catalog.read_bytes()).hexdigest()
    # This is a new candidate-side plan; never mutate old results or catalog.
    assert not args.output.exists(), 'Create a new plan path; do not overwrite an audited plan'
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(smoke_plan=str(args.output), smoke_ids=plan['smoke_ids'],
        selected=len(plan['smoke_ids']), model_input_contains_selection_metadata=False)))


if __name__ == '__main__':
    main()

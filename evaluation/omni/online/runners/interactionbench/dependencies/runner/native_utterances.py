"""Project committed native turns into timed, non-duplicated benchmark emissions.

A response ends only at the model's real ``turn_eos``. Chunk boundaries,
``speak`` markers and intervening listen decisions do not create new answers.
The benchmark clock is the source-video end of the unit containing the first
native speaking token, not the later unit at which its text becomes complete.
No tokens or listen/speak decisions are generated or changed here.
"""
from __future__ import annotations

from copy import deepcopy


TIMESTAMP_POLICY = 'first_native_speak_unit_end'


class NativeUtterances:
    def __init__(self, tokenizer, controls):
        self.tokenizer = tokenizer
        self.turn_end = set(controls['turn_terminator_token_ids'])
        self.unit_end = controls['unit_end_token_id']
        self.speak = set(controls['chunk_speak_token_ids'])
        self.chunk_end = set(controls['chunk_terminator_token_ids'])
        self.chunk_control = self.chunk_end | self.speak | {self.unit_end}
        assert self.turn_end and not (self.turn_end & self.chunk_control)
        assert not (self.speak & (self.chunk_end | {self.unit_end}))
        self.events = []
        self.finished = False
        self._units = []
        self._turns = []
        self._last_unit = None
        self._last_time = None
        self._reset_turn()

    def _reset_turn(self):
        self.ids = []
        self.first = self.last = None
        self.first_unit = self.last_unit = None
        self._first_candidate = None
        self._first_marker = None
        self._first_content = None
        self._last_content = None
        self._last_visible_text = ''
        self._spans = []

    @staticmethod
    def _has_content(text):
        # A partial UTF-8 byte token can decode as only U+FFFD. That is not yet
        # readable content. Keep its original ID; decode the complete turn at
        # close so tokens spanning units are never separately decoded/joined.
        return bool(text.replace('\ufffd', '').strip())

    def _raw_token(self, token, position):
        if (not self._spans or self._spans[-1]['unit_index'] != position['unit_index']
                or self._spans[-1]['token_offset_end'] != position['token_offset']):
            self._spans.append(dict(unit_index=position['unit_index'],
                unit_end_time_s=position['time_s'],
                token_offset_start=position['token_offset'],
                token_offset_end=position['token_offset'], committed_ids=[]))
        span = self._spans[-1]
        span['committed_ids'].append(token)
        span['token_offset_end'] += 1

    def _close(self, completed, time, end_position=None):
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True).strip()
        scored = self._has_content(text)
        audit = dict(native_turn_index=len(self._turns),
            native_turn_complete=bool(completed),
            end_reason='native_turn_eos' if completed else 'evaluation_eof_open_turn',
            full_time_s=time if completed else None,
            end_position=deepcopy(end_position),
            has_scored_content=scored,
            first_native_speak=deepcopy(self._first_candidate),
            first_speak_control=deepcopy(self._first_marker),
            first_content=deepcopy(self._first_content),
            last_content=deepcopy(self._last_content),
            native_text_token_ids=list(self.ids),
            native_raw_token_spans=deepcopy(self._spans))
        self._turns.append(audit)
        if scored:
            assert self._first_candidate is not None and self._first_content is not None
            first = self._first_candidate
            marker = self._first_marker
            last = self._last_content
            self.events.append(dict(t=first['time_s'], content=text,
                first_time_s=first['time_s'],
                full_time_s=time if completed else None,
                last_content_time_s=last['time_s'],
                first_unit=first['unit_index'], last_unit=last['unit_index'],
                native_turn_index=audit['native_turn_index'],
                native_turn_complete=bool(completed), end_reason=audit['end_reason'],
                timestamp_policy=TIMESTAMP_POLICY,
                first_speak_time_s=first['time_s'], first_speak_unit=first['unit_index'],
                first_speak_token_offset=first['token_offset'],
                first_speak_anchor_kind=first['kind'],
                first_speak_control_time_s=marker['time_s'] if marker else None,
                first_speak_control_unit=marker['unit_index'] if marker else None,
                first_content_time_s=self._first_content['time_s'],
                first_content_unit=self._first_content['unit_index'],
                native_text_token_ids=list(self.ids),
                native_raw_token_spans=deepcopy(self._spans)))
        self._reset_turn()

    def add(self, h):
        assert not self.finished, 'Cannot add native units after EOF'
        ids = list(h['native_unit']['committed_ids'])
        assert all(type(token) is int for token in ids)
        end_positions = [i for i, token in enumerate(ids) if token in self.turn_end]
        assert h['native_turn_end_positions'] == end_positions
        if h['native_unit']['native_control_fields'].get('end_of_turn'):
            assert end_positions, 'Native turn-end report lacks a committed terminator'
        unit = h['unit']
        index, time = unit['unit_index'], unit['end']
        assert self._last_unit is None or index > self._last_unit
        assert self._last_time is None or time >= self._last_time
        self._last_unit, self._last_time = index, time
        self._units.append(dict(unit_index=index, unit_end_time_s=time,
            committed_ids=ids, native_turn_end_positions=list(end_positions),
            native_is_listen=h.get('is_listen', h['native_unit'].get('native_is_listen'))))
        for offset, token in enumerate(ids):
            position = dict(unit_index=index, time_s=time, token_offset=offset)
            self._raw_token(token, position)
            if token in self.turn_end:
                self._close(True, time, position)
                continue
            if token in self.speak:
                marker = dict(position, kind='native_speak_control')
                if self._first_marker is None:
                    self._first_marker = marker
                if self._first_candidate is None:
                    self._first_candidate = marker
                continue
            if token in self.chunk_control:
                continue
            # If no speak marker appeared, use the first non-control token
            # as the timing anchor and record the fallback and token IDs.
            if self._first_candidate is None:
                self._first_candidate = dict(position, kind='native_non_control_token_without_speak_marker')
            self.ids.append(token)
            visible = self.tokenizer.decode(self.ids, skip_special_tokens=True).strip()
            if self._has_content(visible):
                if self._first_content is None:
                    self._first_content = dict(position)
                if visible != self._last_visible_text:
                    self._last_content = dict(position)
                self._last_visible_text = visible

    def finish(self):
        if not self.finished:
            # Preserve even an unfinished all-listen/empty-speak tail in audit;
            # it remains absent from formal emissions and earns no silence
            # credit on positive items merely by being an empty turn.
            if self._spans:
                self._close(False, None)
            self.finished = True
        return deepcopy(self.events)

    def audit(self):
        assert self.finished, 'Finalize native history before reading the audit'
        return dict(timestamp_policy=TIMESTAMP_POLICY,
            timestamp_resolution='source unit end; no sub-unit wall-clock interpolation',
            response_boundary='committed_native_turn_eos_only',
            native_decisions_unchanged=True,
            units=deepcopy(self._units), turns=deepcopy(self._turns),
            empty_native_turns=sum(not t['has_scored_content'] for t in self._turns),
            scored_emissions=len(self.events))

    @staticmethod
    def emissions(events):
        return [{k: deepcopy(v) for k, v in event.items()
                 if k not in ('native_text_token_ids', 'native_raw_token_spans')}
                for event in events]

"""Native Duplex with timed task-once input and an injected history policy."""
from __future__ import annotations

import hashlib
from operator import itemgetter

if __package__:
    from .thinker import load_thinker
else:
    from venus_thinker import load_thinker


class NativeInteractionEngine:
    def __init__(self, protocol, history_factory, *, visual_history_seconds):
        self.protocol = protocol
        self.history_factory = history_factory
        self.visual_history_seconds = visual_history_seconds
        self.reader = self.memory = self.last_session_reset = None

    @classmethod
    def from_checkpoint(
        cls, model_path, adapter_path, *, protocol, history_factory,
        context_seconds, visual_history_seconds,
    ):
        fps = protocol.FPS
        if (fps != 2 or protocol.CHUNK_MS != 500
                or protocol.FIRST_CHUNK_MS != protocol.CHUNK_MS + 35
                or protocol.CONTEXT_UNITS != context_seconds * fps):
            raise ValueError(f'InteractionBench requires 2 FPS, 500 ms units and a {context_seconds}s media window')
        from adapters.minicpmo45_lora import load_minicpmo45
        from native_four_role_audit import audit_canonical_tokenizer, audit_native_source
        engine = cls(protocol, history_factory, visual_history_seconds=visual_history_seconds)
        duration = f"Streaming unit duration: {protocol.CHUNK_MS} ms."
        if protocol.SYSTEM_PROMPT.splitlines()[:2] != ["Streaming Omni Conversation.", duration]:
            raise ValueError("System prompt does not declare the configured streaming unit")
        engine.training = dict(duration_ms=protocol.CHUNK_MS,
                               system_prompt_sha256=hashlib.sha256(protocol.SYSTEM_PROMPT.encode()).hexdigest())
        engine.model, engine.runtime = load_thinker(
            load_minicpmo45, model_path, adapter_path,
            init_audio=True, init_tts=True, model_of=itemgetter(0),
        )
        engine.duplex = engine.model.as_duplex(
            generate_audio=False, sliding_window_mode='context',
            chunk_ms=protocol.CHUNK_MS, first_chunk_ms=protocol.FIRST_CHUNK_MS,
            context_max_units=protocol.CONTEXT_UNITS,
            context_previous_max_tokens=protocol.PREVIOUS_TEXT_LIMIT,
        )
        engine.source = audit_native_source(engine.duplex)
        engine.tokenizer_receipt = audit_canonical_tokenizer(engine.duplex, model_path)
        return engine

    def start(self, reader):
        from adapters.native_duplex_session_state import reset_audio_encoder_session
        import torch
        if self.memory is not None:
            raise RuntimeError('Previous item memory manager was not closed')
        protocol = self.protocol
        with torch.inference_mode():
            self.reader = reader
            reset = reset_audio_encoder_session(self.duplex)
            expected = '<|im_start|>system\n' + protocol.SYSTEM_PROMPT + '<|im_end|>'
            prepared = self.duplex.prepare(prefix_system_prompt=protocol.SYSTEM_PROMPT)
            assert prepared == expected
            config = self.duplex.decoder._window_config
            assert config.sliding_window_mode == 'context'
            assert config.context_max_units == protocol.CONTEXT_UNITS
            assert config.context_previous_max_tokens == protocol.PREVIOUS_TEXT_LIMIT
            assert self.duplex.model.audio_past_key_values is None and self.duplex.audio_chunk_idx == 0
            assert not self.duplex.decoder._unit_history
            assert not self.duplex.decoder._previous_token_ids
            self.memory = self.history_factory(self.duplex)
            self.last_session_reset = dict(
                reset, **self.source, tokenizer=self.tokenizer_receipt,
                system_prompt=protocol.SYSTEM_PROMPT, system_prompt_sha256=protocol.SYSTEM_SHA256,
                prepared_system_prompt=prepared, context_units=protocol.CONTEXT_UNITS,
                context_previous_max_tokens=protocol.PREVIOUS_TEXT_LIMIT,
                text_history_policy=protocol.TEXT_HISTORY_POLICY,
                visual_history_seconds=self.visual_history_seconds, visual_fps=protocol.FPS,
                native_chunk_ms=protocol.CHUNK_MS, native_first_chunk_ms=protocol.FIRST_CHUNK_MS,
                sliding_window_mode='context',
                prefill_eviction_policy='selective_media_before_prefill_keep_all_task_response_text',
                training_prompt_contract=self.training,
                original_native_source_contract=self.source,
                independent_item_session=True,
            )

    def execute_unit(self, unit, image, text):
        import torch
        if self.memory is None:
            raise RuntimeError('No active independent item session')
        with torch.inference_mode():
            before = self.memory.before_prefill(unit, text)
            raw_prefill = self.duplex.streaming_prefill(
                audio_waveform=None, frame_list=[image],
                text_list=[text] if text is not None else None,
                max_slice_nums=1, batch_vision_feed=True,
            )
            after_prefill = self.memory.after_prefill(unit, text)
            success = isinstance(raw_prefill, dict) and raw_prefill.get('success') is True
            prefill = dict(success=success,
                pending_logits_present=self.duplex.pending_logits is not None,
                native_mode=self.duplex.current_mode,
                current_turn_ended_before_generate=bool(self.duplex.current_turn_ended),
                actual_text_input=self.protocol.verify_text_prefill(self.duplex, text),
                selective_window_before_prefill=before,
                selective_window_after_prefill=after_prefill)
            if not success or not prefill['pending_logits_present'] or prefill['native_mode'] != 'VISION':
                raise RuntimeError('Native causal visual prefill did not complete')
            self.memory.before_generate()
            original = self.duplex.streaming_generate(
                max_new_speak_tokens_per_chunk=128, decode_mode='greedy', listen_prob_scale=1.0)
            if not isinstance(original, dict) or type(original.get('is_listen')) is not bool:
                raise RuntimeError('Native generation did not report its listen/speak decision')
            receipt = self.memory.after_generate(unit, original)
            committed = list(receipt['committed_ids'])
            if not committed or committed[-1] != self.duplex.tokenizer.convert_tokens_to_ids('</unit>'):
                raise RuntimeError('Native unit did not commit a real unit terminator')
            complete = self.duplex.tokenizer.decode(committed, skip_special_tokens=True)
            if original['is_listen'] and complete.strip():
                raise RuntimeError('A native listen unit contains visible text')
            if receipt.get('complete_generated_text') != complete:
                raise RuntimeError('Cache manager text differs from actual committed native IDs')
            native = dict(committed_ids=committed, complete_text=complete,
                native_is_listen=original['is_listen'], native_return_text=original.get('text'),
                native_control_fields={k:v for k,v in original.items() if k not in ('text', 'audio_waveform')},
                text_history_policy=self.protocol.TEXT_HISTORY_POLICY,
                native_generator_unmodified=True,
                forced_listen=False, forced_speak=False)
            return dict(original, text=complete), native, prefill, receipt

    def controls(self):
        d = self.duplex
        return dict(turn_terminator_token_ids=list(d.turn_terminator_token_ids),
            chunk_terminator_token_ids=list(d.chunk_terminator_token_ids),
            chunk_speak_token_ids=list(d.chunk_speak_token_ids),
            unit_end_token_id=d.tokenizer.convert_tokens_to_ids('</unit>'))

    def end(self, *, abort=False):
        try:
            if self.memory is not None:
                try:
                    self.memory.close(abort=abort)
                finally:
                    self.memory = None
        finally:
            try:
                self.duplex.set_session_stop()
            finally:
                if self.reader is not None:
                    self.reader.close()
                self.reader = None

"""Connect the Thinker and Talker of Realtime-Venus-Omni-1.5 for OmniInteract."""

import hashlib
import os
from pathlib import Path

from model_utils import WindowAudit, require_transformers
from protocol import (
    KV_HIGH, KV_LOW, Model, digest, locked, save,
)
from venus_merged import init_merged_duplex, load_merged_checkpoint, merged_manifest, merged_weight_map
from venus_talker import StreamingTalker, talker_reference


MODEL = Model("realtime_venus_v15", "Realtime-Venus-Omni-1.5", 500, window_audit=True)
TALKER_ASSETS = "assets/token2wav"
TALKER_TOKENIZER = "assets/talker_tokenizer/tokenizer.json"
PROMPT = (
    "Streaming Omni Conversation.\n"
    "Streaming unit duration: 500 ms.\n"
    "<assistant_profile>\n"
    "You are a natural, direct, reliable assistant. Current instructions take precedence over long-term "
    "preferences, then persona defaults. Handle requests directly.\n"
    "</assistant_profile>\n"
    "<tools>\n"
    "No tools available.\n"
    "</tools>"
)


def identify(args):
    manifest = merged_manifest(args.checkpoint)
    root = Path(manifest["checkpoint"])
    speaker = talker_reference(root).relative_to(root).as_posix()
    for name in ("tokenizer.json", TALKER_TOKENIZER, speaker):
        manifest["checkpoint_files"][name] = digest(root / name)
    return manifest


class Venus:
    def __init__(self, checkpoint):
        import torch
        from venus_cache import install_cache_compatibility

        require_transformers("4.57.1")
        install_cache_compatibility()
        torch.manual_seed(0)
        merged = load_merged_checkpoint(checkpoint, with_talker=True)
        merged.thinker.cuda()
        self.d = init_merged_duplex(
            merged, generate_audio=False, sliding_window_mode="basic",
            basic_window_high_tokens=KV_HIGH, basic_window_low_tokens=KV_LOW,
            chunk_ms=500, first_chunk_ms=535, force_listen_count=6,
        )
        self.audit = WindowAudit(self.d)
        if self.d.generate_audio or (self.d.CHUNK_MS, self.d.FIRST_CHUNK_MS, self.d.force_listen_count) != (500, 535, 6):
            raise RuntimeError("Realtime-Venus-Omni-1.5 did not load the 500 ms native audio frontend")

        tokenizer = self.d.tokenizer
        self.interrupt_id = tokenizer.convert_tokens_to_ids("<|interrupt|>")
        if self.interrupt_id in (None, tokenizer.unk_token_id):
            raise ValueError("The checkpoint tokenizer is missing <|interrupt|>")
        self.d.turn_terminator_token_ids = [self.d.turn_eos_token_id, self.interrupt_id]
        self.special = set(tokenizer.all_special_ids) | set(getattr(self.d.decoder, "_all_special_ids", ()))
        self.special.update(self.d.chunk_terminator_token_ids)
        self.special.update(self.d.turn_terminator_token_ids)
        self.special.update(self.d.chunk_speak_token_ids)
        for name in ("<unit>", "</unit>", "<image>", "</image>", "<slice>", "</slice>",
                     "<|tts_bos|>", "<|tts_eos|>", "<|audio_start|>", "<|audio_end|>"):
            token = tokenizer.convert_tokens_to_ids(name)
            if token is not None and token != tokenizer.unk_token_id:
                self.special.add(token)
        self.talker = StreamingTalker(
            self.d, model=merged.talker, load_vocoder=merged.load_vocoder,
            assets=checkpoint / TALKER_ASSETS,
            tokenizer=checkpoint / TALKER_TOKENIZER, reference=talker_reference(checkpoint),
            device=os.environ.get("OMNIINTERACT_TALKER_DEVICE"),
        )

    def begin(self, name):
        self.d.model.audio_past_key_values = None
        prompt = self.d.prepare(prefix_system_prompt=PROMPT)
        if prompt != "<|im_start|>system\n" + PROMPT + "<|im_end|>":
            raise RuntimeError("Realtime-Venus-Omni-1.5 did not initialize the expected system prompt")
        if self.d.decoder._unit_history:
            raise RuntimeError("Realtime-Venus-Omni-1.5 retained units from another sample")
        self.talker.begin_session()

    def step(self, index, audio, frame):
        self.audit.begin_step()
        d = self.d
        state = d.streaming_prefill(audio_waveform=audio, frame_list=[frame] if frame is not None else None,
                                    text_list=None, max_slice_nums=1, batch_vision_feed=True)
        if not state["success"] or d.audio_chunk_idx != index + 1 or d.pending_logits is None:
            raise RuntimeError(f"Missing Realtime-Venus-Omni-1.5 decision logits at step {index}")
        first = len(d.total_ids)
        out = d.streaming_generate(max_new_speak_tokens_per_chunk=128, decode_mode="greedy", listen_prob_scale=1.)
        ids = [int(token) for token in d.total_ids[first:]]
        listen = bool(out["is_listen"])
        interrupted = self.interrupt_id in ids or bool(out.get("speech_interrupted"))
        ended = bool(out["end_of_turn"]) and not interrupted
        if interrupted:
            d.current_turn_ended = True
        visible = [token for token in ids if token not in self.special]
        text = "" if listen else d.tokenizer.decode(visible, skip_special_tokens=True)
        pcm, codes, action = self.talker.step(listen=listen, turn_ended=ended, interrupted=interrupted)
        if not self.audit.events:
            self.audit.enforce()
        info = dict(token_limit=128, ids=ids, speech_action=action, code_count=codes, **self.audit.record())
        return listen, ended, text, pcm, interrupted, info

    def end(self):
        self.d.set_session_stop()


def verify_loaded_weights(engine, checkpoint):
    import torch
    from safetensors import safe_open

    model = engine.d.model
    if Path(model.config._name_or_path).resolve() != checkpoint.resolve():
        raise RuntimeError("Loaded Realtime-Venus-Omni-1.5 model does not point to the configured checkpoint")
    components = {"thinker": model, "talker": engine.talker.model}
    probes = {}
    weight_map = merged_weight_map(checkpoint)
    for prefix, component in components.items():
        keys = sorted(key for key in weight_map if key.startswith(f"{prefix}.")
                      and key.endswith(".self_attn.q_proj.weight"))
        if not keys:
            raise ValueError(f"No attention tensors found for {prefix}")
        for key in (keys[0], keys[len(keys) // 2], keys[-1]):
            with safe_open(checkpoint / weight_map[key], framework="pt", device="cpu") as handle:
                expected = handle.get_slice(key)[:4, :48].to(torch.bfloat16).float().contiguous()
            param = component.get_parameter(key.removeprefix(f"{prefix}."))
            actual = param[:4, :48].detach().to(torch.bfloat16).float().cpu().contiguous()
            if not torch.equal(expected, actual):
                raise RuntimeError(f"Loaded weights do not match the checkpoint for {key}")
            probes[key] = hashlib.sha256(actual.numpy().tobytes()).hexdigest()
    return probes



def load(args, identity):
    checkpoint = Path(identity["checkpoint"])
    engine = Venus(checkpoint)
    probes = verify_loaded_weights(engine, checkpoint)
    with locked(args.run_dir / ".checkpoint.lock"):
        save(args.run_dir / "checkpoint.json", dict(identity, loaded_probes=probes))
    return engine

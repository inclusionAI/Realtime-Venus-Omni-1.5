"""Stream speech from the Thinker outputs of Realtime-Venus-Omni-1.5."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


SPEECH_EOS = 6561
AUDIO_BOS = 151687


def talker_reference(checkpoint):
    """Use the same reference recording for the Thinker and Talker."""
    reference = Path(checkpoint) / "assets" / "reference" / "HT_ref_audio.wav"
    if not reference.is_file():
        raise FileNotFoundError(f"Missing Talker reference: {reference}")
    return reference


def _verify_tokenizer(duplex, talker_tokenizer):
    thinker_file = Path(duplex.model.config._name_or_path) / "tokenizer.json"
    thinker = json.loads(thinker_file.read_text(encoding="utf-8"))
    talker = json.loads(Path(talker_tokenizer).read_text(encoding="utf-8"))
    for key in ("model", "added_tokens", "normalizer", "pre_tokenizer", "post_processor", "decoder"):
        if thinker.get(key) != talker.get(key):
            raise ValueError(f"Thinker and Talker tokenizer definitions differ at {key}")


def _reference_tokens(samples, assets):
    import torch
    from s3tokenizer import load_model
    from s3tokenizer.utils import log_mel_spectrogram

    tokenizer = load_model(str(assets / "speech_tokenizer_v2_25hz.onnx")).eval()
    mel = log_mel_spectrogram(torch.from_numpy(samples)).unsqueeze(0)
    with torch.inference_mode():
        tokens, lengths = tokenizer.quantize(mel, torch.tensor([mel.shape[-1]]))
    ids = tokens[0, :int(lengths[0])].tolist()
    if not ids or any(not 0 <= token <= SPEECH_EOS for token in ids):
        raise ValueError("The reference WAV did not yield valid Talker speaker tokens")
    return ids


@contextmanager
def _vocoder_audio_io():
    """Use SoundFile for the reference WAV and in-memory PCM vocoder output."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **_):
        data, rate = sf.read(uri, dtype="float32", always_2d=True, start=frame_offset, frames=num_frames)
        samples = data.T if channels_first else data
        return torch.from_numpy(np.ascontiguousarray(samples)), rate

    def save(uri, src, sample_rate, channels_first=True, format=None, **_):
        samples = src.detach().float().cpu().numpy()
        if channels_first and samples.ndim == 2:
            samples = samples.T
        sf.write(uri, samples, int(sample_rate), format=(format or "WAV").upper(), subtype="PCM_16")

    with patch.object(torchaudio, "load", load), patch.object(torchaudio, "save", save):
        yield


class StreamingTalker:
    """Synthesize one 500 ms unit at a time with the loaded Talker."""

    def __init__(self, duplex, *, model, load_vocoder, assets, reference, tokenizer, device=None):
        import librosa
        import soundfile as sf
        import torch

        self.duplex = duplex
        self.device = torch.device(device or duplex.device)
        self.assets = Path(assets).resolve(strict=True)
        _verify_tokenizer(duplex, tokenizer)
        samples, _ = librosa.load(reference, sr=16000, mono=True)
        if not len(samples):
            raise ValueError("The Talker reference WAV is empty")
        speaker_ids = _reference_tokens(samples, self.assets)
        self.temp = TemporaryDirectory(prefix="venus-talker-")
        self.reference = str(Path(self.temp.name) / "reference.wav")
        sf.write(self.reference, samples, 16000)
        with torch.cuda.device(self.device), torch.inference_mode():
            self.model = model.to(device=self.device, dtype=torch.bfloat16).eval()
            self.bos = torch.tensor([[AUDIO_BOS]], device=self.device)
            self.speaker = self.model.emb_code[0](torch.tensor([speaker_ids], device=self.device))
            with _vocoder_audio_io():
                self.vocoder = load_vocoder()

        self.turn_eos = duplex.tokenizer.convert_tokens_to_ids("<|turn_eos|>")
        if self.turn_eos in (None, duplex.tokenizer.unk_token_id):
            raise ValueError("The Talker tokenizer is missing <|turn_eos|>")
        tags = ("<delegate>", "</delegate>", "<backend>", "</backend>")
        self.protocol = {duplex.tokenizer.convert_tokens_to_ids(tag): tag for tag in tags}
        self.protocol.pop(duplex.tokenizer.unk_token_id, None)
        self.protocol.pop(None, None)
        self.special = set(duplex.tokenizer.all_special_ids)
        self.special.update(duplex.chunk_speak_token_ids)
        self.special.update(duplex.chunk_terminator_token_ids)
        self.special.update(duplex.turn_terminator_token_ids)
        self.special.update((duplex.tts_pad_id, duplex.tts_bos_token_id, duplex.tts_eos_token_id))
        self.begin_session()

    def begin_session(self):
        self.cursor = 0
        self.in_protocol = False
        self._clear_turn()

    def _clear_turn(self):
        self.past = None
        self.generated = []
        self.buffer = []
        self.in_speech = False

    def _condition(self, tokens, hidden, *, first=False):
        import torch
        import torch.nn.functional as F

        tts = self.model
        text = tts.emb_text(torch.tensor([tokens], device=self.device))
        if hidden is not None:
            hidden = hidden.to(device=self.device, dtype=text.dtype).unsqueeze(0)
            text = text + F.normalize(tts.projector_semantic(tts.projector_semantic_adapter(hidden)), p=2, dim=-1)
        parts = [text, tts.emb_text(self.bos)]
        if first:
            parts.insert(0, self.speaker.to(dtype=text.dtype))
        out = tts.model(inputs_embeds=torch.cat(parts, dim=1), past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        return out.last_hidden_state[:, -1:, :]

    def _generate(self, condition, count):
        import torch

        new_tokens = []
        tts = self.model
        for _ in range(count):
            logits = tts.head_code[0](condition)[:, -1, :].float()
            if self.generated:
                recent = torch.tensor(self.generated[-16:], device=self.device)
                counts = torch.zeros(logits.size(-1), device=self.device)
                counts.scatter_add_(0, recent, torch.ones_like(recent, dtype=counts.dtype))
                penalty = torch.pow(torch.tensor(1.05, device=self.device), counts)
                logits = torch.where(logits < 0, logits * penalty, logits / penalty)
            logits /= 0.8
            top = torch.topk(logits, 25, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < top, -float("inf"))
            probs = logits.softmax(-1)
            ordered, indices = probs.sort(descending=True)
            low_rank = ordered.cumsum(-1) > 0.85
            low_rank[..., 1:] = low_rank[..., :-1].clone()
            low_rank[..., 0] = False
            probs = probs.masked_fill(torch.zeros_like(low_rank).scatter(-1, indices, low_rank), 0)
            probs /= probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            probs = probs.masked_fill(probs < 0.01 * probs.max(), 0)
            probs /= probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            token = int(torch.multinomial(probs[0], 1).item())
            if token == SPEECH_EOS:
                break
            self.generated.append(token)
            new_tokens.append(token)
            embed = tts.emb_code[0](torch.tensor([[token]], device=self.device))
            out = tts.model(inputs_embeds=embed, past_key_values=self.past, use_cache=True)
            self.past = out.past_key_values
            condition = out.last_hidden_state[:, -1:, :]
        return new_tokens

    def _decode(self, codes, *, first=False, final=False):
        import numpy as np

        self.buffer.extend(codes)
        packets = []
        lookahead = int(self.vocoder.flow.pre_lookahead_len)
        minimum = (5 if first else 25) + lookahead
        while len(self.buffer) >= minimum:
            size = min(25 + lookahead, len(self.buffer))
            packets.append(self.vocoder.stream(self.buffer[:size], self.reference, last_chunk=False))
            del self.buffer[:size - lookahead]
        if final and self.buffer:
            packets.append(self.vocoder.stream(self.buffer, self.reference, last_chunk=True))
            self.buffer.clear()
        return np.frombuffer(b"".join(packets), dtype="<i2").astype(np.float32) / 32768

    def step(self, *, listen, turn_ended, interrupted):
        import numpy as np
        import torch

        rows = self.duplex.total_hidden
        tokens, hidden = [], []
        for unit in rows[self.cursor:]:
            for token, state, *_ in unit:
                tag = self.protocol.get(token)
                if tag:
                    self.in_protocol = not tag.startswith("</")
                elif not self.in_protocol and token not in self.special:
                    tokens.append(token)
                    hidden.append(state.reshape(-1))
        self.cursor = len(rows)
        if interrupted or listen:
            self._clear_turn()
            return None, 0, "interrupt" if interrupted else "listen"
        if not tokens and not (turn_ended and self.in_speech):
            return None, 0, "skip_empty"

        packets = []
        total = 0
        with torch.cuda.device(self.device), torch.inference_mode(), _vocoder_audio_io():
            if tokens:
                first = not self.in_speech
                if first:
                    cache, hift = self.vocoder.set_stream_cache(self.reference)
                    self.vocoder.stream_cache = cache
                    self.vocoder.hift_cache_dict = hift
                    self.in_speech = True
                codes = self._generate(self._condition(tokens, torch.stack(hidden), first=first), 12)
                packets.append(self._decode(codes, first=first))
                total += len(codes)
            if turn_ended:
                codes = self._generate(self._condition([self.turn_eos], None), 80)
                packets.append(self._decode(codes, final=True))
                total += len(codes)
                self._clear_turn()
        pcm = np.concatenate(packets)
        return pcm if len(pcm) else None, total, "flush" if turn_ended else "speak"

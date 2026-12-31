"""Force torchaudio to decode/load/save audio via librosa, never torchcodec.

TorchAudio 2.9+ rewired ``torchaudio.load`` onto ``load_with_torchcodec``, which
requires the optional ``torchcodec`` package and raises::

    TorchCodec is required for load_with_torchcodec. Please install torchcodec
    to use this function.

This backend demoes MiniCPM-o and loads every audio through ``librosa``/
``soundfile`` already, so we never want torchcodec in the decode path. Importing
this module monkey-patches ``torchaudio.load`` / ``torchaudio.save`` /
``torchaudio.load_with_torchcodec`` to delegate to librosa/soundfile, so that
any third-party code (transformers, model internals) that still calls
``torchaudio.load`` reads audio the same way the rest of the project does.

Import this module as early as possible -- before transformers/model code is
imported -- so the patch wins the import race.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

try:
    import librosa
except Exception as exc:
    raise RuntimeError("librosa is required for the torchcodec bypass") from exc

try:
    import torch
    import torchaudio
except Exception:
    torch = None
    torchaudio = None


def _load_via_librosa(
    uri,
    frame_offset: int = 0,
    num_frames: int = -1,
    normalize: bool = True,
    channels_first: bool = True,
    format=None,
    buffer_size: int = 4096,
    backend=None,
):
    """Replacement for ``torchaudio.load`` using librosa/soundfile.

    Returns ``(torch.Tensor, sample_rate)`` with the same semantics callers
    expect: a float32 waveform and the native sample rate. ``channels_first``
    is honored (default True -> shape ``(channels, samples)``).
    """

    try:
        data, srate = sf.read(uri, dtype="float32", always_2d=True)
        data = data.T
    except Exception:
        wav, srate = librosa.load(uri, sr=None, mono=True)
        data = wav[:, :]

    # soundfile returned (channels, samples) after the transpose above; a mono
    # track collapses to a single row. Keep it channels_first unless the caller
    # explicitly asked for channels_last (samples, channels).
    if data.shape[0] != 1:
        if not channels_first:
            data = data.T

    total = data.shape[-1]
    if frame_offset and frame_offset > 0:
        data = data[..., frame_offset:]
    if num_frames is not None and num_frames > 0:
        data = data[..., :num_frames]

    tensor = torch.from_numpy(np.ascontiguousarray(data)).float()

    if not channels_first and tensor.dim() == 2:
        tensor = tensor.T

    return tensor, int(srate)


def _save_via_soundfile(
    uri,
    src,
    sample_rate,
    channels_first: bool = True,
    format=None,
    buffer_size: int = 4096,
    backend=None,
) -> None:
    """Replacement for ``torchaudio.save`` using soundfile."""

    if hasattr(src, "detach"):
        arr = src.detach().cpu().numpy()
    else:
        arr = np.asarray(src)

    if channels_first and arr.ndim == 2:
        arr = arr.T

    sf.write(uri, arr, int(sample_rate))


def apply() -> None:
    """Patch torchaudio's file IO to use librosa/soundfile."""

    if torchaudio is None:
        return

    torchaudio.load = _load_via_librosa
    torchaudio.load_with_torchcodec = _load_via_librosa
    if hasattr(torchaudio, "save"):
        torchaudio.save = _save_via_soundfile
    if hasattr(torchaudio, "save_with_torchcodec"):
        torchaudio.save_with_torchcodec = _save_via_soundfile


apply()
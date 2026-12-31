"""The fixed OmniInteract protocol and run identity."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
import fcntl
import hashlib
import json
import math
import os
import sys


CODE = Path(__file__).resolve().parent
# prepare_manifest.py also runs directly from the source tree.
if not (CODE / "venus_kimi.py").is_file():
    sys.path.insert(0, str(CODE.parents[3]))
import venus_kimi as kimi

REPO = Path(os.environ.get("OMNIINTERACT_REPO", CODE.parent)).resolve()
BENCH = REPO.parents[1]
MANIFEST = Path("__VENUS_OMNIINTERACT_MANIFEST__")
DEMO = REPO / "MiniCPM-o-Demo"
SCRATCH = Path(os.environ.get("OMNIINTERACT_SCRATCH", "__VENUS_WORK_PATH_012__"))

INPUT_RATE = 16000
OUTPUT_RATE = 24000
FRAME_EDGE = 448
OPENING_LISTEN_S = 3
KV_HIGH, KV_LOW = 7000, 5000
PACKET_CAP = 24000
SCENE_COUNTS = {"1q1a": 150, "1q1a_math": 60, "1qna": 40}
COLUMNS = ("realtime", "proactive", "nested", "one_q1a_global", "one_qna", "all_global")
SLOT_COUNTS = (638, 184, 240, 1062, 368, 1430)
PROTOCOL = {
    "version": "omniinteract-step-text-v2",
    "audio_frontend": "native_whisper_kv",
    "talker": {"kind": "Venus Talker", "speech_tokens_per_unit": 12},
    "input_rate": INPUT_RATE,
    "output_rate": OUTPUT_RATE,
    "frame_area": FRAME_EDGE ** 2,
    "resize": "preserve aspect ratio, round each dimension, bicubic",
    "frame": "floor((index + 0.5) * step_seconds * source_fps); reject frames after the block",
    "opening_listen_s": OPENING_LISTEN_S,
    "kv": {"mode": "basic", "high": KV_HIGH, "low": KV_LOW},
    "playout": {
        "clock": "input block start",
        "nonfinal_packet_cap_samples": PACKET_CAP,
        "normal_eot": "finish queued speech until interruption, preemption or media end",
        "new_turn_preempts_on": "first non-placeholder playable PCM",
    },
    "text_clock": "input block end, clipped to media duration",
    "score": "IA-QTF1",
    "judge": {"endpoint": kimi.ENDPOINT, "model": kimi.MODEL, "temperature": kimi.TEMPERATURE,
              "max_tokens": 4096, "stream": False},
}


@dataclass(frozen=True)
class Model:
    key: str
    label: str
    step_ms: int
    window_audit: bool = False

    def __post_init__(self):
        if self.step_ms <= 0 or self.step_ms * INPUT_RATE % 1000:
            raise ValueError("step_ms must define a whole number of input audio samples")


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        except BaseException:
            pending.unlink()
            raise
    pending.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def matches_protocol(spec):
    """Accept the Talker display alias only if all evaluation parameters match."""
    recorded = {key: spec.get(key) for key in PROTOCOL}
    talker = recorded["talker"]
    if isinstance(talker, dict) and talker.get("kind") == "talker":
        recorded["talker"] = dict(talker, kind=PROTOCOL["talker"]["kind"])
    return recorded == PROTOCOL


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def count_steps(duration, step_ms):
    return math.ceil(duration * 1000 / step_ms - 1e-8)

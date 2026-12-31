source "$(dirname "$0")/env.sh"
test -x "$OMNIMMI_BIN/ffmpeg" && test -x "$OMNIMMI_BIN/ffprobe" || {
    echo "OmniMMI requires ffmpeg and ffprobe in OMNIMMI_BIN." >&2
    exit 1
}
"$PY" -B - <<'PYCODE'
from importlib.metadata import version

packages = ["torch", "numpy", "Pillow", "transformers", "tokenizers", "accelerate", "librosa"]
print("packages", {name: version(name) for name in packages})
assert version("transformers") == "4.57.1"
PYCODE

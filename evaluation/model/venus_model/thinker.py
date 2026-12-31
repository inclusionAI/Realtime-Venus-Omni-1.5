"""Use the Thinker implementation supplied by the active Transformers runtime."""

from pathlib import Path


TRANSFORMERS_VERSION = "4.57.1"


def require_transformers():
    import transformers

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Expected Transformers {TRANSFORMERS_VERSION}, loaded {transformers.__version__}. "
            "Install the repository requirements.txt in the inference environment."
        )


def thinker_class():
    require_transformers()
    from transformers import Qwen3ForCausalLM

    return Qwen3ForCausalLM


def create_thinker(config):
    return thinker_class()(config)


def load_thinker(loader, *args, model_of=None, **kwargs):
    """Keep the checkpoint loader and check its Thinker after initialization."""
    result = loader(*args, **kwargs)
    model = result if model_of is None else model_of(result)
    if not isinstance(getattr(model, "llm", None), thinker_class()):
        raise TypeError("Checkpoint did not load Qwen3ForCausalLM from the active Transformers runtime")
    return result


def stage_thinker_bridge(source: Path, destination: Path):
    """Route a private copy of a duplex server's model constructor through this file."""
    text = source.read_text(encoding="utf-8")
    original = "        self.llm = Qwen3ForCausalLM(config)\n"
    if text.count(original) != 1:
        raise ValueError(f"Unexpected Thinker constructor in {source}")
    bridged = text.replace(
        original,
        "        from .venus_thinker import create_thinker\n\n"
        "        self.llm = create_thinker(config)\n",
        1,
    )
    compile(bridged, str(destination), "exec")
    bridge = destination.with_name("venus_thinker.py")
    if destination.is_symlink() or bridge.is_symlink():
        raise ValueError("The Thinker bridge requires a private runtime copy")
    bridge.write_bytes(Path(__file__).read_bytes())
    destination.write_text(bridged, encoding="utf-8")

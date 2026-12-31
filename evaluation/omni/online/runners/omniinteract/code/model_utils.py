"""Helpers shared by native token-window adapters and their private runtime views."""
from dataclasses import replace
from pathlib import Path

from protocol import KV_HIGH, KV_LOW, digest


def require_transformers(version):
    from importlib.metadata import version as installed
    actual = installed("transformers")
    if actual != version:
        raise RuntimeError(f"Expected Transformers {version}, got {actual}. Source env.sh for this model.")


def set_window(duplex):
    decoder = duplex.decoder
    config = replace(decoder._window_config, sliding_window_mode="basic",
                     basic_window_high_tokens=KV_HIGH, basic_window_low_tokens=KV_LOW)
    decoder.set_window_config(config)
    decoder.set_window_enabled(True)


class WindowAudit:
    def __init__(self, duplex):
        set_window(duplex)
        self.decoder = duplex.decoder
        self.native_enforce = self.decoder.enforce_window
        self.decoder.enforce_window = self.enforce
        self.events = []

    def enforce(self):
        d = self.decoder
        before, count = d.get_cache_length(), len(d._unit_history)
        config = d._window_config
        if (not d._window_enabled or config.sliding_window_mode != "basic"
                or (config.basic_window_high_tokens, config.basic_window_low_tokens) != (KV_HIGH, KV_LOW)
                or d._pending_unit_id is not None):
            raise RuntimeError("Native basic token window changed")
        result = self.native_enforce()
        after = d.get_cache_length()
        dropped = count - len(d._unit_history)
        if after != d._system_preserve_length + sum(unit["length"] for unit in d._unit_history):
            raise RuntimeError(f"Inconsistent native window accounting: {before} -> {after}")
        self.events.append((before, after, dropped))
        return result

    def begin_step(self):
        self.events.clear()

    def record(self):
        if not self.events or self.decoder._pending_unit_id is not None:
            raise RuntimeError("Expected complete native window transitions")
        info = dict(kv_before=max(event[0] for event in self.events), kv_after=self.events[-1][1],
                    kv_dropped_units=sum(event[2] for event in self.events),
                    kv_units=len(self.decoder._unit_history), kv_prefix=self.decoder._system_preserve_length)
        if len(self.events) > 1:
            info["kv_checks"] = list(self.events)
        return info


def patch_code(path, destination, changes):
    source = Path(path).read_text()
    for before, after in changes.items():
        if source.count(before) != 1:
            raise ValueError(f"Unexpected model source in {path} around {before[:60]!r}")
        source = source.replace(before, after, 1)
    compile(source, str(destination), "exec")
    Path(destination).write_text(source)


def link_metadata(source, destination, excluded=()):
    for path in source.iterdir():
        if (path.name.startswith(".") or path.name == "__pycache__" or path.name in excluded
                or path.suffix == ".safetensors"):
            continue
        (destination / path.name).symlink_to(path)


def adapter_identity(path):
    return dict(path=str(path), config_sha256=digest(path / "adapter_config.json"),
                weights_sha256=digest(path / "adapter_model.safetensors"))

"""Runtime adapters for the current visual PA evaluation."""
import json
import os
from pathlib import Path

D = Path(os.environ['B']) / 'sources/omnimmi'


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def runtime():
    import torch
    from venus_cache import install_cache_compatibility

    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    install_cache_compatibility()

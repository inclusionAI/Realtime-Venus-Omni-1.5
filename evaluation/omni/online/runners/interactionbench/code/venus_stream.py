"""Load the published Realtime-Venus-Omni-1.5 checkpoint with the benchmark's streaming policy."""

from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

RUNNER = Path(__file__).resolve().parents[1] / 'dependencies/runner'
PROMPT_FILE = RUNNER / 'venus_system_prompt.txt'
TOKENS = ('<delegate>', '</delegate>', '<backend>', '</backend>', '<|interrupt|>')


def read(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def system_prompt():
    prompt = PROMPT_FILE.read_text(encoding="utf-8").rstrip("\r\n")
    required = "Streaming unit duration: 500 ms."
    if prompt.count(required) != 1:
        raise ValueError("Expected the current 500 ms Realtime-Venus-Omni-1.5 system prompt")
    return prompt


from venus_merged import init_merged_duplex, load_merged_checkpoint, merged_manifest as checkpoint_manifest


def load_engine(spec, *, sliding_window='context', allocator_fraction=None):
    import torch
    import transformers
    from venus_thinker import TRANSFORMERS_VERSION
    devices = torch.cuda.device_count()
    if devices != 1 or transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f'Expected one visible inference device and Transformers {TRANSFORMERS_VERSION}, '
                           f'found {devices} devices and Transformers {transformers.__version__}')
    torch.cuda.set_device(0)
    if allocator_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(float(allocator_fraction), 0)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    os.environ['INTERACTION_FPS'] = '2'
    sys.path[:0] = [str(RUNNER), str(RUNNER / 'runtime')]
    from venus_cache import install_cache_compatibility
    install_cache_compatibility()

    import interaction_protocol as protocol
    chunk_ms = 500
    if (protocol.FPS, protocol.CHUNK_MS, protocol.FIRST_CHUNK_MS, protocol.CONTEXT_UNITS) != (2, chunk_ms, chunk_ms + 35, 16):
        raise ValueError('Unexpected native stream protocol')
    protocol.SYSTEM_PROMPT = spec['system_prompt']
    protocol.SYSTEM_SHA256 = hashlib.sha256(protocol.SYSTEM_PROMPT.encode()).hexdigest()
    from native_text_history_window import NativeTextHistoryWindow
    from venus_interaction import NativeInteractionEngine

    model = Path(spec['checkpoint'])

    class CheckpointEngine(NativeInteractionEngine):
        def __init__(self):
            history = partial(NativeTextHistoryWindow, window_seconds=8.0, expected_fps=protocol.FPS)
            super().__init__(protocol, history, visual_history_seconds=8)
            merged = load_merged_checkpoint(model, with_talker=False)
            self.model = merged.thinker.cuda()
            self.model.config.audio_chunk_length = chunk_ms / 1000
            self.runtime = dict(checkpoint=str(model), checkpoint_format=spec['checkpoint_format'])
            self.duplex = init_merged_duplex(
                merged, generate_audio=False, sliding_window_mode=sliding_window,
                chunk_ms=protocol.CHUNK_MS, first_chunk_ms=protocol.FIRST_CHUNK_MS,
                context_max_units=protocol.CONTEXT_UNITS,
                context_previous_max_tokens=protocol.PREVIOUS_TEXT_LIMIT, force_listen_count=0)
            self.duplex.turn_terminator_token_ids = [self.duplex.turn_eos_token_id]
            assert (self.duplex.CHUNK_MS,self.duplex.FIRST_CHUNK_MS)==(chunk_ms, chunk_ms + 35)
            original = inspect.unwrap(self.duplex.streaming_prefill)
            source_path = Path(inspect.getsourcefile(original))
            if not source_path.is_file() or hash_file(source_path) != spec['checkpoint_files']['modeling_thinker.py']:
                raise ValueError('The loaded native code differs from the chosen checkpoint')
            tokenizer = self.duplex.tokenizer
            registered = read(model / 'added_tokens.json')
            token_ids = {token: tokenizer.convert_tokens_to_ids(token) for token in TOKENS}
            embedding_count = self.model.llm.get_input_embeddings().num_embeddings
            if any(token_ids[token] != registered[token] or not 0 <= token_ids[token] < embedding_count
                   for token in TOKENS):
                raise ValueError('Extended tokenizer IDs do not match checkpoint embedding rows')
            self.training = dict(prompt_source=str(PROMPT_FILE), template_sha256=protocol.SYSTEM_SHA256)
            self.source = dict(checkpoint_native_source=str(source_path), mixed_input_fix=True)
            self.tokenizer_receipt = dict(extended_token_ids=token_ids,
                                          tokenizer_config_sha256=spec['checkpoint_files']['tokenizer_config.json'])

    return CheckpointEngine, protocol

"""Compatibility with the reference Realtime-Venus-Omni-1.5 checkpoint's native caches on Transformers 4.57.1."""
import ast
from collections.abc import Sequence
import copy
import inspect
import textwrap
from types import MethodType


class LayerTensors(Sequence):
    """Expose the legacy key/value lists as views of modern DynamicCache layers."""

    def __init__(self, cache, attribute):
        self.cache, self.attribute = cache, attribute

    def __len__(self):
        return len(self.cache.layers)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [getattr(layer, self.attribute) for layer in self.cache.layers[index]]
        return getattr(self.cache.layers[index], self.attribute)

    def __setitem__(self, index, value):
        layer = self.cache.layers[index]
        if not layer.is_initialized:
            layer.lazy_initialization(value)
        setattr(layer, self.attribute, value)


def install_cache_compatibility():
    from transformers.cache_utils import DynamicCache, DynamicLayer

    if hasattr(DynamicCache(), "key_cache"):
        return

    def tensors(attribute):
        def get(cache):
            return LayerTensors(cache, attribute)

        def set_all(cache, values):
            values = list(values)
            if not cache.layers:
                cache.layers.extend(DynamicLayer() for _ in values)
            if len(cache.layers) != len(values):
                raise RuntimeError("Native cache changed layer count")
            view = get(cache)
            for index, value in enumerate(values):
                view[index] = value

        return property(get, set_all)

    DynamicCache.key_cache = tensors("keys")
    DynamicCache.value_cache = tensors("values")


def align_prefill(duplex):
    """Preserve the reference frontend's mixed-input logit handling."""
    original = inspect.unwrap(duplex.streaming_prefill)
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    text_steps = [node for node in fn.body if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Name) and node.test.id == "has_text"]
    if len(text_steps) != 1:
        raise RuntimeError("Expected one native text-prefill step")
    branches = [node for node in ast.walk(text_steps[0]) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "mode == 'TEXT'"]
    if len(branches) != 1:
        raise RuntimeError("Expected one native TEXT/mixed branch")
    branch = branches[0]
    expected = ast.dump(ast.parse("self.pending_logits, _ = self.decoder.feed(text_embeds, return_logits=True)").body[0])
    legacy = ast.dump(ast.parse("self.decoder.feed(text_embeds)").body[0])
    if len(branch.body) != 1 or ast.dump(branch.body[0]) != expected or len(branch.orelse) != 1:
        raise RuntimeError("Unexpected native mixed-prefill structure")
    old = ast.dump(branch.orelse[0])
    if old not in (legacy, expected):
        raise RuntimeError("Unexpected native mixed-prefill operation")
    if old != expected:
        branch.orelse = copy.deepcopy(branch.body)
        fn.decorator_list = []
        ast.fix_missing_locations(tree)
        namespace = dict(original.__globals__)
        source = inspect.getsourcefile(original)
        exec(compile(tree, source + ":omniinteract_mixed_input", "exec"), namespace)
        duplex.streaming_prefill = MethodType(namespace[fn.name], duplex)

"""Backwards-compatibility shim for transformers' DynamicCache API.

transformers >= 4.57 restructured the cache layer:

* ``DynamicCache`` no longer exposes ``.key_cache`` / ``.value_cache`` lists.
  Layer-wise key/value tensors now live on a list of ``DynamicLayer`` objects
  accessible via ``cache.layers`` (each layer exposing ``.keys`` / ``.values``),
  with ``cache.get_seq_length()`` for the sequence length.
* The module-level helpers ``as_dynamic_cache`` / ``get_kv_cache_length`` were
  also removed from ``transformers.cache_utils``.

This module's model code (``modeling_minicpmo_unified.py`` and ``utils.py``) was
written against the old API and reads (and sometimes writes in place to)
``cache.key_cache`` / ``cache.value_cache`` directly in many places. Rather than
touching every call site, this shim restores the old attribute surface on
``DynamicCache`` when it is missing, backed by a *live* mutable proxy so that
both reads (``cache.key_cache[i]``) and in-place updates
(``cache.key_cache[i] = x``) work against the new ``cache.layers`` structure.

Importing this module installs the shim as a side effect and is idempotent:
on older transformers versions that already provide ``.key_cache`` it is a no-op.
"""

from __future__ import annotations

from typing import Any, Iterator

import torch
from transformers.cache_utils import DynamicCache


class _LayerCacheList:
    """Mutable proxy bridging legacy ``cache.key_cache[i]`` onto the new
    ``cache.layers[i].keys`` structure (or ``.values`` for ``value_cache``).

    Supports ``len``, iteration, indexing and -- critically -- item assignment
    so the model's in-place cache-mutation code keeps working.
    """

    __slots__ = ("_parent", "_attr")

    def __init__(self, parent: DynamicCache, attr: str) -> None:
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_attr", attr)

    @property
    def _layers(self) -> list:
        return getattr(self._parent, "layers", [])

    def __len__(self) -> int:
        return len(self._layers)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return (getattr(layer, self._attr) for layer in self._layers)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return getattr(self._layers[idx], self._attr)

    def __setitem__(self, idx: int, value: torch.Tensor) -> None:
        # Propagate the in-place write to the underlying layer's tensor slot,
        # so ``cache.get_seq_length()`` and future reads observe the change.
        setattr(self._layers[idx], self._attr, value)


def _get_usable_length_compat(self, mandatory_seq_len: int, layer_idx: int = 0) -> int:
    """Restore the pre-4.57 ``Cache.get_usable_length`` semantics.

    For an unbounded (dynamic) cache the usable length is
    ``max(existing_cache_seq_len, mandatory_seq_len)``. We read the existing
    seq length from the appropriate sub-cache so the legacy call sites
    (whisper encoder offsetting, siglip flash-attn ``kv_seq_len``) keep
    behaving as they did on old transformers.
    """
    # EncoderDecoderCache delegates to its self-attention sub-cache.
    self_cache = getattr(self, "self_attention_cache", None)
    if self_cache is not None and not isinstance(self, DynamicCache):
        return _get_usable_length_compat(self_cache, mandatory_seq_len, layer_idx)

    existing_len = 0
    get_seq = getattr(self, "get_seq_length", None)
    if callable(get_seq):
        # ``DynamicCache.get_seq_length`` in 4.57 takes an optional layer_idx;
        # try with it first, then fall back to the no-arg form.
        try:
            existing_len = int(get_seq(layer_idx))
        except TypeError:
            try:
                existing_len = int(get_seq())
            except Exception:
                existing_len = 0
        except Exception:
            existing_len = 0
    if existing_len <= 0:
        # Fall back to the live ``key_cache`` proxy populated by this shim.
        try:
            key_cache = self.key_cache  # type: ignore[attr-defined]
            if key_cache and layer_idx < len(key_cache) and key_cache[layer_idx].numel():
                existing_len = int(key_cache[layer_idx].shape[-2])
        except Exception:
            existing_len = 0
    return max(existing_len, int(mandatory_seq_len))


def _install_cache_compat() -> None:
    # Restore ``.key_cache`` / ``.value_cache`` (live mutable proxy) when absent.
    #
    # transformers >= 4.57 replaced the plain ``.key_cache`` / ``.value_cache``
    # lists with a ``cache.layers`` structure, so direct attribute assignment
    # like ``cache.key_cache = [tensors]`` breaks (property has no setter).
    # On older versions (≤ 4.51) those attributes are plain mutable lists on
    # each *instance* and assignment works fine — in that case we must NOT
    # overwrite them with a read-only class-level property.
    #
    # Gate: only install the property shim when key_cache is NOT a plain list
    # at the instance level.
    _dc_test = DynamicCache()
    _needs_shim = not isinstance(getattr(_dc_test, "key_cache", None), list)
    del _dc_test

    if _needs_shim and not isinstance(DynamicCache.__dict__.get("key_cache"), property) and "key_cache" not in DynamicCache.__dict__:

        @property
        def key_cache(self) -> _LayerCacheList:  # type: ignore[no-redef]
            return _LayerCacheList(self, "keys")

        @property
        def value_cache(self) -> _LayerCacheList:  # type: ignore[no-redef]
            return _LayerCacheList(self, "values")

        DynamicCache.key_cache = key_cache
        DynamicCache.value_cache = value_cache

    # Restore ``get_usable_length`` on the cache classes when absent.
    if not callable(getattr(DynamicCache, "get_usable_length", None)):
        DynamicCache.get_usable_length = _get_usable_length_compat
    try:
        from transformers.cache_utils import EncoderDecoderCache
        if not callable(getattr(EncoderDecoderCache, "get_usable_length", None)):
            EncoderDecoderCache.get_usable_length = _get_usable_length_compat
    except Exception:
        pass


_install_cache_compat()
# Re-export for explicit import sites.
_install_cache_compat_export: Any = None
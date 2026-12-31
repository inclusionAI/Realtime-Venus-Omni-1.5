"""Load trusted startup extensions once. No import path comes from the browser or model."""
from __future__ import annotations

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import inspect
from pathlib import Path
import sys
from uuid import uuid4

from .daily import daily_tools
from .registry import ToolRegistry
from .traces import Traces


def _extension(name):
    if not name.endswith(".py"):
        return import_module(name)
    path = Path(name).expanduser().resolve(strict=True)
    spec = spec_from_file_location("_venus_tools_" + uuid4().hex, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the tools module")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def register_module(traces: Traces, module_name: str, *, allow_legacy=False) -> Traces:
    """Register a trusted module. Only the standalone CLI accepts a prebuilt collection."""
    if not isinstance(module_name, str) or not module_name.strip():
        raise ValueError("Expected a trusted Python module or .py file")
    module = _extension(module_name)
    register = getattr(module, "register", None)
    if register is None and allow_legacy and isinstance(getattr(module, "traces", None), Traces):
        return module.traces
    if not callable(register) or inspect.iscoroutinefunction(register):
        raise ValueError("The tools module must export a synchronous register(traces) function")
    result = register(traces)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise ValueError("register(traces) must run synchronously")
    return traces


def load_catalog(module_name=None, *, data_file=None) -> ToolRegistry:
    """Build the web host's immutable set of permitted tools, before opening a socket."""
    traces = daily_tools(structured=True, data_file=data_file)
    if module_name is not None:
        register_module(traces, module_name)
    catalog = traces.registry(ask_backend=True)
    for tool in catalog.tools.values():
        if tool.speech is None:
            raise ValueError(f"{tool.name} needs speak_fields or a speech rule for web use")
    return catalog

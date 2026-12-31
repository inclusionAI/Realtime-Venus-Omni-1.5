"""Previous import paths for hosts that integrate individual Harness components.

Each alias points at the canonical module, so both paths share the same classes,
registries and exceptions. Do not load copies of modules under different names.
"""
from importlib import import_module
import sys


def _alias(old, new):
    name = f"{__package__}.{old}"
    target = import_module("." + new, __package__)
    parent, _, attr = name.rpartition(".")
    sys.modules[name] = target
    setattr(sys.modules[parent], attr, target)


def install():
    for old, new in {
        "settings": "config.settings", "prompts": "config.prompts",
        "factory": "core.factory", "backends": "agents.llm.providers",
        "skills": "core.contracts.skills", "core.venus": "core.bridge.venus",
        "daily": "tools.daily.queries", "daily.source": "tools.daily.source",
        "omni": "protocol", "omni.protocol": "protocol.parser",
        "omni.tools": "tools.registry", "omni.traces": "tools.traces",
        "omni.polish": "tools.polish", "omni.batch": "tools.batch",
    }.items():
        _alias(old, new)

    for package, modules in {
        "contracts": "backend config errors models",
        "context": "buffers media policy",
        "engine": "delegate_parser events harness pipeline prompt runtime scheduler session stages",
        "output": "delivery formatter frontend result_manager results speech",
        "storage": "private_files workspace",
    }.items():
        for module in modules.split():
            _alias(f"core.{module}", f"core.{package}.{module}")

    for old, new, modules in (
        ("omni", "protocol", "direct session"),
        ("bridge", "core.bridge", "boundary config contracts execution host runtime serving"),
        ("jobs", "core.jobs", "faults feedback manager messages models progress"),
        ("llm", "agents.llm", "backends delegate gemini planner"),
    ):
        if old != "omni":
            _alias(old, new)
        for module in modules.split():
            _alias(f"{old}.{module}", f"{new}.{module}")

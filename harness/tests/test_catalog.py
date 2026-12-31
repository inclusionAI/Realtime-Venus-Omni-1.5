"""Offline checks for the shared catalog and its per-session permissions."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import Fact, Traces, load_catalog
from harness.tools import ToolRegistry
from harness.tools.registry import UnavailableTool


class CatalogTests(unittest.TestCase):
    def test_registry_and_nested_bindings_are_read_only(self):
        catalog = load_catalog()
        tool = catalog.tools["check_workday"]
        with self.assertRaises(AttributeError):
            catalog.ask_backend = False
        with self.assertRaises(TypeError):
            catalog.tools["alias"] = tool
        with self.assertRaises(AttributeError):
            tool.parameters[0].required = False

    def test_editing_a_preview_cannot_change_later_schemas_or_dispatch(self):
        catalog = load_catalog()
        preview = {item["name"]: item for item in catalog.definitions("gemini")}
        params = preview["check_workday"]["parameters"]
        params["required"].clear()
        params["properties"]["date"]["type"] = "integer"
        schema = catalog.schema("check_workday")
        self.assertEqual(schema["required"], ["date"])
        self.assertEqual(schema["properties"]["date"]["type"], "string")
        for arguments in ({}, {"date": 1}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                catalog.parse(json.dumps({"name": "check_workday", "arguments": arguments}))

    def test_restriction_cannot_restore_filtered_tools_or_delegation(self):
        catalog = load_catalog()
        local = catalog.restrict(ask_backend=True, allow=["check_workday"])
        retry = local.restrict(ask_backend=True, allow=["check_workday", "ask_backend"])
        self.assertEqual(retry.names, ("check_workday",))
        with self.assertRaises(UnavailableTool):
            retry.parse('{"name":"ask_backend","arguments":{"task":"hello"}}')
        with self.assertRaises(ValueError):
            local.restrict(ask_backend=False, allow=["get_exchange_rate"])
        self.assertTrue(catalog.ask_backend)

    def test_bad_speech_fields_leave_no_registration(self):
        traces = Traces()

        def lookup():
            return {"room": "R301"}

        for fields in ((), "room", ("room", "room"), ("room.id",), (None,),
                       ("x" * 65,), [f"key{i}" for i in range(13)]):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "speak_fields"):
                traces.trace(lookup, speak_fields=fields)
        self.assertEqual(traces.registry().names, ())
        fields = ["room"]
        traces.trace(lookup, speak_fields=fields)
        fields.append("private")
        rule = traces.registry().tools["lookup"].speech
        self.assertEqual(rule.select({"room": "R301", "private": "x"}, False),
                         ({"room": "R301"}, ["R301"]))

    def test_python_file_with_spaces_can_register_an_executable_tool(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules):
            path = Path(root, "会议室 tools.py")
            path.write_text(
                'from harness.omni.tools import Fact\n'
                'def register(traces):\n'
                '    @traces.trace(speak_fields=("seats",))\n'
                '    def capacity(rows: int):\n'
                '        return Fact("", {"seats": rows * 4})\n',
                encoding="utf-8",
            )
            catalog = load_catalog(str(path))
            call = catalog.parse('{"name":"capacity","arguments":{"rows":2}}')
            result = asyncio.run(catalog.tools[call.name].execute(call.arguments, "zh"))
            self.assertEqual(result, Fact("", {"seats": 8}))

    def test_legacy_imports_share_the_same_classes(self):
        from harness.omni import tools, traces

        self.assertIs(tools.ToolRegistry, ToolRegistry)
        self.assertIs(tools.Fact, Fact)
        self.assertIs(tools.UnavailableTool, UnavailableTool)
        self.assertIs(traces.Traces, Traces)

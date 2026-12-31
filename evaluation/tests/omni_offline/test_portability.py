"""Guard against adding build-machine paths or local data to the source distribution."""

import ast
import json
import re
import unittest
from pathlib import Path, PureWindowsPath

from omni_eval.cli import BENCHMARKS


class PortabilityTest(unittest.TestCase):
    root = Path(__file__).resolve().parents[2] / "omni/offline"

    def test_example_has_only_relative_locations(self):
        cfg = json.loads((self.root / "config.example.json").read_bytes())
        self.assertEqual(set(BENCHMARKS), set(cfg["benchmarks"]))
        model_path = Path(cfg["model"]["path"])
        self.assertFalse(model_path.is_absolute() or PureWindowsPath(model_path).drive)
        self.assertEqual((self.root / model_path).resolve(), self.root.parents[2] / "weights/model")
        entries = [cfg["output"]]
        for spec in cfg["benchmarks"].values():
            entries.append(spec["root"])
            for key, value in spec.get("options", {}).items():
                if key in ("prompts", "probe_times", "judgments", "annotation"):
                    entries.append(value)
        for entry in entries:
            self.assertFalse(Path(entry).is_absolute() or PureWindowsPath(entry).drive)
            self.assertNotIn("..", Path(entry).parts)
            self.assertFalse(entry.startswith("~"))

    def test_no_machine_paths_or_embedded_endpoints(self):
        sources = list((self.root / "omni_eval").rglob("*.py"))
        self.assertTrue(sources, "Missing Omni Offline source files")
        for src in sources:
            tree = ast.parse(src.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                value = node.value.strip()
                location = f"{src.name} line {node.lineno}"
                self.assertFalse(
                    re.match(r"^(?:~?/|[a-z]:[/\\]|\\\\)[\w.]+[/\\]", value, re.I), location
                )
                self.assertNotRegex(value, r"https?://", location)
                self.assertNotRegex(value, r"[\w.-]+@[\w.-]+\.\w+", location)

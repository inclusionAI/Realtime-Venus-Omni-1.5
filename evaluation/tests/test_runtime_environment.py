import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online_eval import configured_value, runtime_environment


class RuntimeEnvironmentTest(unittest.TestCase):
    def test_shell_binding_accepts_virtualenv_path_with_spaces(self):
        python = "/workspace/shared environment/bin/python"
        self.assertEqual(shlex.split(configured_value("python", python, {}, Path.cwd())), [python])

    def test_stdlib_precedes_archived_dependencies(self):
        with tempfile.TemporaryDirectory() as archive:
            (Path(archive) / "dataclasses.py").write_text("raise RuntimeError('archived backport')\n")
            with patch.dict(os.environ, PYTHONPATH=archive):
                env = runtime_environment(sys.executable)
            subprocess.run([
                sys.executable, "-c",
                "import dataclasses, sysconfig; from pathlib import Path; "
                "assert Path(dataclasses.__file__).parent == Path(sysconfig.get_path('stdlib'))",
            ], env=env, check=True)

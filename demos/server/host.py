"""Loopback web and tool host. API keys stay on the web host. CLI and workspace are host-controlled."""
import asyncio
import os
import secrets
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from harness.agents.config import codex_environment

from .. import MODEL_NAME
from .providers import DEFAULTS, Profiles


class LocalAgent:
    """Bind each connection to the chosen provider. Chat alone needs no workspace."""

    def __init__(self, workspace, runtime, environ=None, *, codex_network=False):
        self.profiles = Profiles(environ)
        self._default = workspace is None
        self.workspace = (Path.home() / "Venus" / "Workspace" if self._default
                          else Path(workspace).expanduser().absolute())
        self.codex_network = codex_network
        self.path = runtime / "harness.json"
        self.ticket = secrets.token_urlsafe(32)

    def _workspace(self):
        # Reject a redirected default and broad locations even when chosen via "..".
        home = Path.home().resolve()
        root = self.workspace.resolve()
        if (root == home or root in home.parents or root == Path(root.anchor)
                or self.workspace.is_symlink()
                or (self._default and root != home / "Venus" / "Workspace")):
            raise ValueError("Choose a dedicated Codex workspace")
        parent = root
        while not parent.exists():
            if parent == parent.parent:
                raise ValueError("Workspace drive is unavailable")
            parent = parent.parent
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise ValueError("Workspace is unavailable")
        return root

    def check_codex(self, *, prepare=False):
        home = Path.home()
        display = (Path("~") / self.workspace.relative_to(home)
                   if self.workspace.is_relative_to(home) else self.workspace)
        result = dict(ready=False, reason="unavailable", workspace=str(display))
        exe = shutil.which("codex")
        if not exe:
            return dict(result, reason="not_installed")
        try:
            root = self._workspace()
        except (OSError, ValueError, RuntimeError):
            return dict(result, reason="workspace")
        try:
            auth = subprocess.run([exe, "login", "status"], stdin=subprocess.DEVNULL,
                                  env=codex_environment(), cwd=self.path.parent,
                                  capture_output=True, timeout=3, check=False)
            if auth.returncode not in (0, 1):
                return result
            if auth.returncode or not any(
                line.strip().lower().startswith(b"logged in")
                for line in (auth.stdout + b"\n" + auth.stderr).splitlines()
            ):
                return dict(result, reason="signed_out")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return result
        if prepare:
            from harness.config.settings import save_setup
            try:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                if root != self._workspace():
                    return dict(result, reason="workspace")
                save_setup(dict(workspace=str(root), codex=dict(network_access=self.codex_network),
                                feedback=dict(proactive_progress=True, journal_path=":memory:")),
                           self.path)
            except (OSError, ValueError, RuntimeError):
                return dict(result, reason="workspace")
        return dict(result, ready=True, reason="ready")

    async def status(self):
        return {**self.profiles.public(), "codex": await asyncio.to_thread(self.check_codex)}

    def valid_ticket(self, ticket):
        return bool(ticket and ticket.isascii() and secrets.compare_digest(ticket, self.ticket))

    async def authorize(self, name, ticket, handle):
        if not self.valid_ticket(ticket):
            return False, None
        if name == "codex" and not handle:
            return (await asyncio.to_thread(self.check_codex, prepare=True))["ready"], None
        profile = self.profiles.resolve(name, handle)
        return profile is not None, profile


def run(args):
    from .app import create_app
    from harness.tools import load_catalog
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    with tempfile.TemporaryDirectory(prefix="venus-") as tmp, ThreadPoolExecutor(1) as pool:
        runtime = Path(tmp)
        (runtime / "tmp").mkdir()
        agent = LocalAgent(args.workspace, runtime, codex_network=args.codex_network)
        # The CLI and media subprocesses should not inherit API credentials.
        for name in DEFAULTS:
            os.environ.pop(name.upper() + "_API_KEY", None)
        catalog = load_catalog(args.tools_module, data_file=args.daily_data)
        if args.mode == "web":
            from ..model.remote import RemoteRuntime
            model = pool.submit(RemoteRuntime, args.model_port).result()
        else:
            from ..model.runtime import Runtime
            model = pool.submit(Runtime).result()
        cfg = SimpleNamespace(harness=True, runtime=runtime, trace=args.trace,
                              agent=agent, tool_catalog=catalog)
        app = create_app(cfg, model, pool)
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
        print(f"{MODEL_NAME} ready at http://127.0.0.1:{args.port}/", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=args.port, proxy_headers=False, ws_max_size=2**21,
                    ws_max_queue=32, ws_per_message_deflate=False, access_log=False,
                    log_level="info" if args.trace else "warning", timeout_graceful_shutdown=15)

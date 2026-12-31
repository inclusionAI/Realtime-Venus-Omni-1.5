"""General has its own runtime budget and Codex configuration."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..config import validate_model_options
from .vision import VisionConfig


def codex_environment():
    """Pass CLI login, platform, locale and transport settings only.

    In particular do not forward credentials for other APIs, cloud services,
    session secrets or shell startup hooks from the web/model host.
    """
    allowed = {
        "HOME", "USER", "LOGNAME", "PATH", "SHELL", "TMPDIR", "TEMP", "TMP",
        "USERPROFILE", "USERNAME", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC",
        "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
        "LANG", "LANGUAGE", "TZ", "TERM", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
        "XDG_CACHE_HOME", "XDG_RUNTIME_DIR", "CODEX_HOME", "CODEX_API_KEY",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE",
        "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    }
    allowed.update({"LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_MESSAGES", "LC_TIME", "LC_NUMERIC"})
    return {k: os.environ[k] for k in os.environ if k.upper() in allowed}


@dataclass(frozen=True, slots=True)
class GeneralAgentConfig:
    command: tuple[str, ...] = ("codex", "app-server")
    workspace: str = "./general-workspace"
    model: str | None = None
    effort: str | None = None
    approval_policy: str = "never"
    sandbox: str = "workspace-write"
    network_access: bool = False
    vision: VisionConfig = field(default_factory=VisionConfig)
    control_timeout_s: float = 30
    execution_timeout_s: float = 1800
    interrupt_timeout_s: float = 10
    result_ttl_s: float = 300
    queue_timeout_s: float = 300

    def __post_init__(self):
        validate_model_options(self.model, self.effort, allow_inherit=True)
        if not isinstance(self.workspace, (str, Path)) or not str(self.workspace).strip():
            raise ValueError("General requires a dedicated workspace")
        root = Path(self.workspace).expanduser().resolve()
        if root in (Path(root.anchor), Path.home().resolve()):
            raise ValueError("Choose a dedicated task directory")
        object.__setattr__(self, "workspace", str(root))
        if (
            isinstance(self.command, str)
            or not self.command
            or not all(isinstance(part, str) and part.strip() for part in self.command)
            or self.approval_policy != "never"
        ):
            raise ValueError("invalid General command or approval policy")
        if self.sandbox not in {"read-only", "workspace-write"}:
            raise ValueError("General sandbox must be read-only or workspace-write")
        if type(self.network_access) is not bool:
            raise TypeError("network_access must be boolean")
        for name in (
            "control_timeout_s",
            "execution_timeout_s",
            "interrupt_timeout_s",
            "result_ttl_s",
            "queue_timeout_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_env(cls):
        return cls(
            command=(os.getenv("GENERAL_CODEX_BINARY", "codex"), "app-server"),
            workspace=str(
                Path(os.getenv("GENERAL_WORKSPACE", "").strip() or "./general-workspace")
                .expanduser()
                .resolve()
            ),
            model=os.getenv("GENERAL_CODEX_MODEL") or None,
            effort=os.getenv("GENERAL_CODEX_EFFORT") or None,
            approval_policy=os.getenv("GENERAL_APPROVAL_POLICY", "never"),
            sandbox=os.getenv("GENERAL_SANDBOX", "workspace-write"),
            execution_timeout_s=float(os.getenv("GENERAL_EXECUTION_TIMEOUT_S", "1800")),
            result_ttl_s=float(os.getenv("GENERAL_RESULT_TTL_S", "300")),
        )

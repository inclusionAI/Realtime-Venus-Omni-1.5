"""Safe, bounded filesystem delivery for long delegate documents."""

from __future__ import annotations

from pathlib import Path

from harness.core.contracts.config import WorkspaceConfig
from harness.core.contracts.errors import HarnessError
from harness.core.contracts.models import DelegateRequest, WorkspaceFile

from .private_files import private_output


class WorkspaceNotConfiguredError(HarnessError):
    pass


class WorkspaceWriteError(HarnessError):
    pass


class WorkspaceWriter:
    def __init__(self, config: WorkspaceConfig) -> None:
        self._config = config

    @property
    def configured(self) -> bool:
        return self._config.root_path is not None

    def write_document(self, request: DelegateRequest, text: str) -> WorkspaceFile:
        root = self._config.root_path
        if root is None:
            raise WorkspaceNotConfiguredError("workspace is not configured")
        if len(text) > self._config.max_document_chars:
            raise WorkspaceWriteError("document exceeds configured workspace limit")
        try:
            filename = "delegate-{}.md".format(request.work_id[:12])
            if Path(filename).name != filename:
                raise ValueError("invalid document identifier")
            relative = Path(self._config.documents_subdir) / filename
            target = root / relative
            with private_output(root, relative) as handle:
                handle.write(text.encode("utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkspaceWriteError("workspace write failed") from exc
        return WorkspaceFile(
            path=str(target),
            relative_path=str(target.relative_to(root)),
            char_count=len(text),
        )

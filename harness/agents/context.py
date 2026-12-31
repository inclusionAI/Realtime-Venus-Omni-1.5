"""Task-owned evidence, retained until the run ends; never reads live buffers."""

from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
from contextlib import nullcontext
from pathlib import Path

from harness.core.storage.private_files import private_dir, private_input, private_output
from .contracts import AgentRequest, WorkArtifact


class FrozenAgentContext:
    def __init__(
        self,
        request: AgentRequest,
        workspace: Path,
        *,
        revision: str = "",
        artifact_dir: Path | None = None,
        image_dir: Path | None = None,
    ):
        self.active = True
        self.identity = (request.session_id, request.work_id)
        self.context = copy.deepcopy(request.context)
        self.workspace = workspace.absolute()
        self.artifact_dir = artifact_dir
        self.inputs = {}
        if revision and (Path(revision).name != revision or revision in {".", ".."}):
            raise ValueError("invalid input revision")
        images = {image.name for image in request.images}
        input_dir = Path("inputs") / revision
        with private_dir(self.workspace, input_dir):
            pass
        for item in request.inputs:
            if item.name in self.inputs:
                raise ValueError("duplicate input filename")
            if item.name in images:
                if image_dir is None:
                    raise ValueError("visual inputs require a temporary directory")
                root, relative = image_dir, Path(item.name)
            else:
                root, relative = self.workspace, input_dir / item.name
            with private_output(root, relative) as handle:
                handle.write(item.data)
            self.inputs[item.name] = {
                "name": item.name,
                "path": str(root / relative),
                "mime_type": item.mime_type,
                "size_bytes": len(item.data),
                "sha256": hashlib.sha256(item.data).hexdigest(),
            }

    def fetch(self, identity: tuple[str, str], arguments: dict):
        if not self.active or identity != self.identity:
            raise ValueError("context lease does not belong to an active run")
        if set(arguments) - {"section", "offset", "max_chars"}:
            raise ValueError("unknown context arguments")
        section = arguments.get("section", "inventory")
        if section == "inventory":
            value = {
                "sections": ["snapshot", "inputs"],
                "inputs": list(self.inputs.values()),
            }
        elif section == "snapshot":
            value = self.context
        elif section == "inputs":
            value = list(self.inputs.values())
        else:
            raise ValueError("unknown frozen context section")
        offset, limit = arguments.get("offset", 0), arguments.get("max_chars", 8000)
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 16000
        ):
            raise ValueError("invalid context bounds")
        text = json.dumps(value, ensure_ascii=False)
        return {
            "text": text[offset : offset + limit],
            "next_offset": offset + limit if offset + limit < len(text) else None,
        }

    def artifact(self, name: str) -> WorkArtifact:
        if not self.active:
            raise ValueError("context lease expired")
        relative = (self.workspace / name).relative_to(self.workspace)
        if not relative.parts or relative.parts[0].casefold() == "inputs":
            raise ValueError("input files are not generated artifacts")
        path = self.workspace / relative
        destination = nullcontext()
        if self.artifact_dir is not None:
            # Keep old Work downloads stable when a continuation edits the same file.
            path = self.artifact_dir / relative
            root = self.workspace.parent
            destination = private_output(root, path.relative_to(root))
        digest, size = hashlib.sha256(), 0
        with private_input(self.workspace, relative) as source, destination as archive:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
                if archive is not None:
                    archive.write(chunk)
        return WorkArtifact(
            str(path),
            mimetypes.guess_type(path)[0] or "application/octet-stream",
            size,
            digest.hexdigest(),
        )

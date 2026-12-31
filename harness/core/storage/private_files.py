"""Private runtime files under a trusted root, never through agent-created links."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
from uuid import uuid4


@contextmanager
def private_dir(root: Path, relative: Path, *, create=True):
    """Walk one component at a time. Pin the directory on POSIX, including macOS."""
    if relative.anchor or ".." in relative.parts:
        raise ValueError("invalid workspace directory")
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "posix":
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink() or current.resolve() != current:
                raise ValueError("invalid workspace directory")
            if create:
                current.mkdir(mode=0o700, exist_ok=True)
        yield current, None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in relative.parts:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield Path("."), fd
    finally:
        os.close(fd)


@contextmanager
def private_output(root: Path, relative: Path):
    """Publish a complete new file without replacing an existing path."""
    if relative.name in {"", ".", ".."}:
        raise ValueError("invalid workspace file")
    with private_dir(root, relative.parent) as (base, directory):
        temp = base / (".venus-" + uuid4().hex)
        target = base / relative.name
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            if directory is None:
                # On Windows rename fails if the target exists.
                os.rename(temp, target)
            else:
                os.link(temp, target, src_dir_fd=directory, dst_dir_fd=directory,
                        follow_symlinks=False)
        finally:
            try:
                os.unlink(temp, dir_fd=directory)
            except FileNotFoundError:
                pass


@contextmanager
def private_input(root: Path, relative: Path):
    """Only snapshot regular, single-link files inside this task."""
    if relative.name in {"", ".", ".."}:
        raise ValueError("invalid workspace file")
    with private_dir(root, relative.parent, create=False) as (base, directory):
        name = base / relative.name
        if directory is None and name.is_symlink():
            raise ValueError("invalid artifact")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(name, flags, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("expected a regular artifact file")
            yield stream

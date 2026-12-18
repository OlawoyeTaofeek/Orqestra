"""File tools confined to one folder: the model can never read or write outside it.

    tools=[*oq.toolkit.files(folder="./data")]                   # read_file, list_dir, glob, grep
    tools=[*oq.toolkit.files(folder="./out", mode="write")]      # also write_file and edit_file
    tools=[oq.toolkit.read_file(folder="./data")]                # or one at a time

Every path is resolved (``..``, absolute paths and symbolic links included) and must stay inside the folder. Large
files are read in pieces (``start`` and ``limit`` in lines). Writing never replaces a file unless ``overwrite=True``,
and ``edit_file`` replaces one exact, unique piece of text. Writes are side effects: they are not retried, and guards
such as ``oq.tools.ReadOnly`` block them.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any, Literal

from orqestra.core.errors import ConfigurationError
from orqestra.tools.decorator import FunctionTool, tool

__all__ = ["FileToolError", "edit_file", "files", "glob", "grep", "list_dir", "read_file", "write_file"]

_MAX_READ_BYTES = 5_000_000
_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".ruff_cache", ".pytest_cache"})


class FileToolError(ValueError):
    """A file operation was refused or failed. The message is written for the model to read."""


class _Folder:
    def __init__(self, folder: str | os.PathLike[str]) -> None:
        root = Path(folder).expanduser().resolve()

        if not root.is_dir():
            raise ConfigurationError(f"File tools need an existing folder; {str(folder)!r} is not one.")

        self.root = root

    def path(self, relative: str) -> Path:
        """``relative`` inside the folder, or ``FileToolError``."""
        given = Path(relative.strip() or ".")
        target = (given if given.is_absolute() else self.root / given).resolve()

        if target != self.root and self.root not in target.parents:
            raise FileToolError(f"{relative!r} is outside the folder you may use. Use paths relative to it, like 'notes/a.txt'.")

        return target

    def show(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."


def _text(path: Path, shown: str) -> str:
    if not path.is_file():
        raise FileToolError(f"{shown} does not exist or is not a file.")

    if path.stat().st_size > _MAX_READ_BYTES:
        raise FileToolError(f"{shown} is larger than {_MAX_READ_BYTES:,} bytes; use grep to find the part you need.")

    data = path.read_bytes()

    if b"\x00" in data[:8192]:
        raise FileToolError(f"{shown} is a binary file, not text.")

    return data.decode("utf-8", errors="replace")


# ============================================================================
# READING
# ============================================================================


def read_file(*, folder: str | os.PathLike[str], name: str = "read_file", max_lines: int = 400) -> FunctionTool[..., Any]:
    """A tool that reads text files in ``folder``, in pieces of lines."""
    box = _Folder(folder)

    def read_file(path: str, start: int = 1, limit: int = 200) -> str:
        """Read a text file. Lines are numbered; read long files in pieces.

        Args:
            path: The file, relative to the folder (e.g. "reports/may.md").
            start: The first line to read, from 1.
            limit: How many lines to read (at most 400).
        """
        target = box.path(path)
        lines = _text(target, path).splitlines()
        first = max(start, 1)
        count = max(1, min(limit, max_lines))
        part = lines[first - 1 : first - 1 + count]

        if not part and lines:
            raise FileToolError(f"{path} has {len(lines)} lines; start must be at most {len(lines)}.")

        body = "\n".join(f"{number:>5}  {line}" for number, line in enumerate(part, start=first))
        left = len(lines) - (first - 1 + len(part))

        return body + (f"\n[{left} more lines: read again with start={first + len(part)}]" if left > 0 else "")

    return tool(read_file, name=name, timeout=20.0, run_sync_in_thread=True, tags=("toolkit", "files"))


def list_dir(*, folder: str | os.PathLike[str], name: str = "list_dir", max_entries: int = 500) -> FunctionTool[..., Any]:
    """A tool that lists a directory inside ``folder``."""
    box = _Folder(folder)

    def list_dir(path: str = ".") -> list[dict[str, Any]]:
        """List the files and folders in a folder.

        Args:
            path: The folder, relative to the root ("." for the root).
        """
        target = box.path(path)

        if not target.is_dir():
            raise FileToolError(f"{path} is not a folder.")

        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:max_entries]

        return [
            {"name": entry.name + ("/" if entry.is_dir() else ""), "size": entry.stat().st_size if entry.is_file() else None}
            for entry in entries
            if entry.name not in _SKIP_DIRS
        ]

    return tool(list_dir, name=name, timeout=20.0, run_sync_in_thread=True, tags=("toolkit", "files"))


def glob(*, folder: str | os.PathLike[str], name: str = "glob", max_results: int = 200) -> FunctionTool[..., Any]:
    """A tool that finds files by name pattern inside ``folder``."""
    box = _Folder(folder)

    def glob(pattern: str) -> list[str]:
        """Find files whose path matches a pattern, e.g. "**/*.md" or "reports/2026-*.csv".

        Args:
            pattern: A glob pattern relative to the folder.
        """
        if pattern.startswith(("/", "\\")) or ".." in Path(pattern).parts:
            raise FileToolError("The pattern must be relative to the folder and cannot contain '..'.")

        found: list[str] = []

        for path in sorted(box.root.glob(pattern)):
            if any(part in _SKIP_DIRS for part in path.relative_to(box.root).parts):
                continue

            resolved = path.resolve()

            if resolved.is_file() and (resolved == box.root or box.root in resolved.parents):
                found.append(box.show(path))

            if len(found) >= max_results:
                break

        return found

    return tool(glob, name=name, timeout=30.0, run_sync_in_thread=True, tags=("toolkit", "files"))


def grep(*, folder: str | os.PathLike[str], name: str = "grep", max_matches: int = 100) -> FunctionTool[..., Any]:
    """A tool that searches file contents inside ``folder``."""
    box = _Folder(folder)

    def grep(pattern: str, path: str = ".", files: str = "*", ignore_case: bool = True) -> list[str]:
        """Search text files for a regular expression. Returns "file:line: text" for each match.

        Args:
            pattern: A regular expression, e.g. "invoice\\s+\\d+".
            path: A folder (or one file) to search, relative to the root.
            files: Only files whose name matches this glob, e.g. "*.md".
            ignore_case: Match upper and lower case alike.
        """
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise FileToolError(f"{pattern!r} is not a valid regular expression: {exc}.") from exc

        start = box.path(path)
        candidates = [start] if start.is_file() else [p for p in sorted(start.rglob("*")) if p.is_file()]
        matches: list[str] = []

        for candidate in candidates:
            if any(part in _SKIP_DIRS for part in candidate.relative_to(box.root).parts) or not fnmatch.fnmatch(candidate.name, files):
                continue

            if candidate.resolve() != box.root and box.root not in candidate.resolve().parents:
                continue

            try:
                text = _text(candidate, box.show(candidate))
            except FileToolError:
                continue

            for number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{box.show(candidate)}:{number}: {line.strip()[:300]}")

                    if len(matches) >= max_matches:
                        return [*matches, f"[stopped at {max_matches} matches: narrow the pattern or the path]"]

        return matches

    return tool(grep, name=name, timeout=60.0, run_sync_in_thread=True, tags=("toolkit", "files"))


# ============================================================================
# WRITING
# ============================================================================


def write_file(*, folder: str | os.PathLike[str], name: str = "write_file", max_chars: int = 1_000_000, needs_approval: bool = False) -> FunctionTool[..., Any]:
    """A tool that creates text files inside ``folder`` (a side effect; replaces a file only with ``overwrite=True``)."""
    box = _Folder(folder)

    def write_file(path: str, content: str, overwrite: bool = False) -> str:
        """Create a text file (and its folders).

        Args:
            path: The new file, relative to the folder.
            content: The full text to write.
            overwrite: Replace the file if it already exists.
        """
        target = box.path(path)

        if len(content) > max_chars:
            raise FileToolError(f"The content is longer than {max_chars:,} characters.")

        if target.exists() and not overwrite:
            raise FileToolError(f"{path} already exists. Pass overwrite=true to replace it, or use edit_file to change part of it.")

        if target.is_dir():
            raise FileToolError(f"{path} is a folder.")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")  # exactly as given: no \r\n added on Windows

        return f"Wrote {len(content):,} characters to {box.show(target)}."

    return tool(write_file, name=name, side_effects=True, needs_approval=needs_approval, timeout=20.0, run_sync_in_thread=True, tags=("toolkit", "files"))


def edit_file(*, folder: str | os.PathLike[str], name: str = "edit_file", needs_approval: bool = False) -> FunctionTool[..., Any]:
    """A tool that replaces one exact, unique piece of text in a file inside ``folder`` (a side effect)."""
    box = _Folder(folder)

    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one exact piece of text in a file. ``old`` must appear exactly once.

        Args:
            path: The file, relative to the folder.
            old: The exact text to replace, with enough around it to be unique.
            new: The text to put in its place.
        """
        target = box.path(path)
        text = _text(target, path)

        if old and "\r\n" in text and "\r\n" not in old and text.count(old) == 0:  # a Windows file; the model wrote \n
            old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")

        count = text.count(old) if old else 0

        if count != 1:
            raise FileToolError(
                f"The text to replace appears {count} times in {path}; it must appear exactly once. "
                + ("Include more of the surrounding text." if count > 1 else "Read the file and copy the text exactly.")
            )

        target.write_text(text.replace(old, new, 1), encoding="utf-8", newline="")

        return f"Edited {box.show(target)}."

    return tool(edit_file, name=name, side_effects=True, needs_approval=needs_approval, timeout=20.0, run_sync_in_thread=True, tags=("toolkit", "files"))


def files(*, folder: str | os.PathLike[str], mode: Literal["read", "write"] = "read", needs_approval: bool = False) -> list[FunctionTool[..., Any]]:
    """All file tools for ``folder``: reading ones, plus ``write_file`` and ``edit_file`` with ``mode="write"``."""
    if mode not in ("read", "write"):
        raise ConfigurationError("files mode must be 'read' or 'write'.")

    tools = [read_file(folder=folder), list_dir(folder=folder), glob(folder=folder), grep(folder=folder)]

    if mode == "write":
        tools += [write_file(folder=folder, needs_approval=needs_approval), edit_file(folder=folder, needs_approval=needs_approval)]

    return tools

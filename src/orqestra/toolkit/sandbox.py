"""Run code the model writes, in a sandbox: ``run_python``.

    >>> analyst = oq.Agent(model, tools=[oq.toolkit.run_python()])                       # Docker, no network
    >>> oq.toolkit.run_python(files={"sales.csv": data}, output_folder="charts")          # inputs in, outputs back
    >>> oq.toolkit.run_python(backend="subprocess")                                       # no Docker: NOT isolated

Backends:

* ``docker`` (the default; ``auto`` picks it when Docker answers): each call runs in a fresh container that is
  removed afterwards. No network (unless ``network=True``), a memory and CPU cap, a process cap, no Linux
  capabilities, no privilege escalation, a read-only root, an unprivileged user, and only a scratch folder
  (``/work``) the code may write to. This is the isolation to use for code you did not write.
* ``subprocess``: a separate Python process in a scratch folder, with a time limit, an empty environment (no API
  keys), and on Linux and macOS CPU, memory and file-size limits. It is **not a security boundary**: the code can
  read your files and use the network. Use it only for trusted work where Docker is not available; it is never
  chosen automatically.

The model sees ``stdout``, ``stderr``, the exit code, whether it timed out, and the files the code created.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Literal

from orqestra.core.errors import ConfigurationError, ToolExecutionError
from orqestra.tools.decorator import FunctionTool, tool

__all__ = ["SandboxResult", "docker_available", "run_code", "run_python"]

Backend = Literal["auto", "docker", "subprocess"]

SandboxResult = dict[str, Any]


@cache
def docker_available() -> bool:
    """Whether a Docker engine answers on this machine (checked once per process)."""
    if shutil.which("docker") is None:
        return False

    try:
        done = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return False

    return done.returncode == 0 and bool(done.stdout.strip())


def run_python(
    *,
    backend: Backend = "auto",
    image: str = "python:3.12-slim",
    python: str = "python",
    timeout: float = 30.0,
    memory_mb: int = 512,
    cpus: float = 1.0,
    network: bool = False,
    files: Mapping[str, str | bytes] | str | os.PathLike[str] | None = None,
    output_folder: str | os.PathLike[str] | None = None,
    max_output_chars: int = 8_000,
    needs_approval: bool = False,
    name: str = "run_python",
) -> FunctionTool[..., Any]:
    """A tool that runs a Python program the model writes, in a sandbox, and returns what it printed.

    Args:
        backend: ``docker``, ``subprocess`` (not isolated; see the module docs) or ``auto`` (Docker if it answers,
            else an error that says what to do: never a silent fall back to an unisolated run).
        image: The Docker image (it must have Python; pull it once: ``docker pull python:3.12-slim``).
        python: The Python command inside the image.
        timeout: Seconds a program may run; it is stopped after that.
        memory_mb: Memory cap (Docker; on Linux and macOS also for ``subprocess``).
        cpus: CPU cap (Docker).
        network: Let the program use the network (Docker; off by default).
        files: Files placed next to the program before each run (``{"sales.csv": text}``), read with plain ``open``.
            A folder instead: its files (top level, 50 MB in all at most) are read again before every run, so a file
            another tool saved there earlier in the run is there too.
        output_folder: Where files the program creates are copied after each run (else they are discarded).
        max_output_chars: The most of ``stdout`` and ``stderr`` returned to the model, each.
        needs_approval: Ask a person before each run.
    """
    if timeout <= 0 or memory_mb < 16 or cpus <= 0 or max_output_chars < 100:
        raise ValueError("run_python needs timeout > 0, memory_mb >= 16, cpus > 0 and max_output_chars >= 100.")

    if backend not in ("auto", "docker", "subprocess"):
        raise ValueError(f"backend must be 'auto', 'docker' or 'subprocess', not {backend!r}.")

    source: Path | None = Path(files) if isinstance(files, str | os.PathLike) else None
    given = {} if source is not None else dict(files or {})  # type: ignore[arg-type]
    out = Path(output_folder) if output_folder is not None else None

    if source is not None and not source.is_dir():
        raise ValueError(f"files: {source} is not a folder.")

    def run_python(code: str) -> SandboxResult:
        """Run a Python program and get what it printed. Use print() for anything you want to see.

        Each call starts fresh: nothing is kept between calls, and the network is off. Files given to you are in
        the current folder. Standard library only unless told otherwise.

        Args:
            code: The complete program.
        """
        return run_code(
            code, backend=backend, image=image, python=python, timeout=timeout, memory_mb=memory_mb, cpus=cpus,
            network=network, files=_folder_files(source) if source is not None else given, output_folder=out,
            max_output_chars=max_output_chars,
        )

    return tool(
        run_python, name=name, needs_approval=needs_approval, timeout=timeout + 60.0, run_sync_in_thread=True, tags=("toolkit", "code"),
    )


def run_code(
    code: str,
    *,
    backend: Backend = "auto",
    image: str = "python:3.12-slim",
    python: str = "python",
    timeout: float = 30.0,
    memory_mb: int = 512,
    cpus: float = 1.0,
    network: bool = False,
    files: Mapping[str, str | bytes] | None = None,
    output_folder: Path | None = None,
    max_output_chars: int = 8_000,
) -> SandboxResult:
    """Run ``code`` once in the chosen sandbox (what the ``run_python`` tool calls). See ``run_python`` for options."""
    chosen = _choose(backend)

    with tempfile.TemporaryDirectory(prefix="orqestra-sandbox-") as folder:
        work = Path(folder)
        _place(work, code, files or {})
        before = {path.relative_to(work).as_posix() for path in work.rglob("*")}
        began = time.monotonic()

        if chosen == "docker":
            (work / _BOOT).write_text(_BOOTSTRAP.format(seconds=max(1, round(timeout))), encoding="utf-8")
            before.add(_BOOT)
            stdout, stderr, code_, timed_out = _docker(work, image, python, timeout, memory_mb, cpus, network)
        else:
            stdout, stderr, code_, timed_out = _subprocess(work, timeout, memory_mb)

        created = sorted(path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file() and path.relative_to(work).as_posix() not in before)

        if output_folder is not None and created:
            for relative in created:
                target = output_folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(work / relative, target)

    return {
        "exit_code": code_,
        "timed_out": timed_out,
        "stdout": _clip(stdout, max_output_chars),
        "stderr": _clip(stderr, max_output_chars),
        "files_created": created,
        "duration_ms": round((time.monotonic() - began) * 1000),
        "sandbox": chosen,
    }


def _choose(backend: Backend) -> Literal["docker", "subprocess"]:
    if backend == "subprocess":
        return "subprocess"

    if docker_available():
        return "docker"

    raise ConfigurationError(
        "run_python needs Docker to isolate the code, and no Docker engine answers here. Start Docker (or install it), "
        "or, only for code you trust, pass backend='subprocess' (a plain local process: it can read your files and "
        "use the network)."
    )


_FOLDER_LIMIT = 50 * 1024 * 1024


def _folder_files(folder: Path) -> dict[str, bytes]:
    """The regular files at the top of ``folder`` (no links, no sub-folders), at most 50 MB in all."""
    found: dict[str, bytes] = {}
    total = 0

    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            continue

        total += path.stat().st_size

        if total > _FOLDER_LIMIT:
            raise ToolExecutionError(f"The files in {folder.name} add up to more than 50 MB; give run_python fewer files.", tool_name="run_python")

        found[path.name] = path.read_bytes()

    return found


def _place(work: Path, code: str, files: Mapping[str, str | bytes]) -> None:
    for name, content in files.items():
        target = (work / name).resolve()

        if work.resolve() not in target.parents:
            raise ConfigurationError(f"Sandbox file name {name!r} must stay inside the sandbox folder.")

        target.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")

    (work / "main.py").write_text(code, encoding="utf-8")

    with contextlib.suppress(OSError):  # the container's unprivileged user must be able to write here (Linux hosts)
        os.chmod(work, 0o777)


def _docker(work: Path, image: str, python: str, timeout: float, memory_mb: int, cpus: float, network: bool) -> tuple[str, str, int | None, bool]:
    name = f"orqestra-sandbox-{uuid.uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "--init", "--name", name,
        "--network", "bridge" if network else "none",
        "--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m", "--cpus", str(cpus), "--pids-limit", "128",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
        "--tmpfs", "/tmp:rw,size=64m", "--user", "65534:65534",
        "--volume", f"{work}:/work:rw", "--workdir", "/work",
        "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "PYTHONUNBUFFERED=1", "--env", "HOME=/tmp", "--env", "MPLCONFIGDIR=/tmp",
        image, python, f"/work/{_BOOT}",
    ]

    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout + 60, check=False)
    except subprocess.TimeoutExpired as exc:  # the container did not stop: remove it
        subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=30, check=False)
        return _text(exc.stdout), _text(exc.stderr), None, True

    stderr = _text(done.stderr)

    if done.returncode == 125:  # docker itself failed (no such image, bad option): say so plainly
        raise ConfigurationError(f"Docker could not start the sandbox ({image}): {stderr.strip()[:500]}. Pull the image first: docker pull {image}")

    if done.returncode == _ALARM_EXIT:  # the program's own clock stopped it at ``timeout``
        return _text(done.stdout), stderr, None, True

    return _text(done.stdout), stderr, done.returncode, False


_BOOT = ".orqestra_boot.py"
_ALARM_EXIT = 128 + 14  # SIGALRM
_BOOTSTRAP = """import os, runpy, signal, sys

def _stop(number, frame):
    sys.stderr.write("\\nStopped: the program ran longer than {seconds} seconds.\\n")
    sys.stderr.flush()
    os._exit(142)

signal.signal(signal.SIGALRM, _stop)
signal.alarm({seconds})  # the time limit starts when the program does, not when the container is being created
sys.argv = ["main.py"]
runpy.run_path("/work/main.py", run_name="__main__")
"""


def _subprocess(work: Path, timeout: float, memory_mb: int) -> tuple[str, str, int | None, bool]:
    environment = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}

    for keep in ("SYSTEMROOT", "TEMP", "TMP", "PATH"):  # Windows needs SYSTEMROOT to start Python; no keys pass
        if keep in os.environ:
            environment[keep] = os.environ[keep]

    limits = _posix_limits(timeout, memory_mb) if os.name == "posix" else None

    try:
        done = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", str(work / "main.py")],
            cwd=work, env=environment, capture_output=True, timeout=timeout, check=False, preexec_fn=limits,
        )
    except subprocess.TimeoutExpired as exc:
        return _text(exc.stdout), _text(exc.stderr), None, True

    return _text(done.stdout), _text(done.stderr), done.returncode, False


def _posix_limits(timeout: float, memory_mb: int) -> Any:
    def apply() -> None:  # pragma: no cover - runs in the child on Linux and macOS
        if sys.platform != "win32":  # resource exists only there (and this tells the type checker so)
            import resource

            cpu = int(timeout) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_FSIZE, (50 * 2**20, 50 * 2**20))

            with contextlib.suppress(ValueError, OSError):  # macOS refuses an address-space limit
                resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))

    return apply


def _text(value: bytes | str | None) -> str:
    if value is None:
        return ""

    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    return f"{text[: limit // 2]}\n... [{len(text) - limit:,} characters cut] ...\n{text[-limit // 2 :]}"

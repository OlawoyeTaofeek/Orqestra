"""run_python: the Docker sandbox (its flags, and live when OQTEST_DOCKER_IMAGE names an image) and the local
subprocess backend."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.testing import FakeProvider, Reply
from orqestra.toolkit import sandbox
from orqestra.toolkit.sandbox import run_code


def local(code: str, **options: Any) -> dict[str, Any]:
    return run_code(code, backend="subprocess", timeout=options.pop("timeout", 20), **options)


def test_the_subprocess_backend_runs_code_with_its_files_and_returns_what_it_made(tmp_path: Path) -> None:
    result = local(
        "import csv\nrows = list(csv.DictReader(open('sales.csv')))\nprint(sum(int(r['naira']) for r in rows))\nopen('out/total.txt', 'w').write('6000')",
        files={"sales.csv": "day,naira\n1,1000\n2,2000\n3,3000\n", "out/.keep": ""},
        output_folder=tmp_path,
    )

    assert result["exit_code"] == 0 and result["stdout"].strip() == "6000" and result["sandbox"] == "subprocess"
    assert result["files_created"] == ["out/total.txt"] and (tmp_path / "out" / "total.txt").read_text() == "6000"


def test_no_api_key_reaches_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    result = local("import os\nprint(sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k))")

    assert result["stdout"].strip() == "[]"


def test_errors_timeouts_and_long_output() -> None:
    failed = local("raise ValueError('bad input')")
    assert failed["exit_code"] == 1 and "ValueError: bad input" in failed["stderr"]

    slow = local("import time\ntime.sleep(30)", timeout=1)
    assert slow["timed_out"] and slow["exit_code"] is None

    long = local("print('x' * 50_000)", max_output_chars=1_000)
    assert len(long["stdout"]) < 1_200 and "characters cut" in long["stdout"]


def test_auto_never_falls_back_to_an_unisolated_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "docker_available", lambda: False)

    with pytest.raises(oq.errors.ConfigurationError, match="needs Docker to isolate"):
        run_code("print(1)")

    with pytest.raises(oq.errors.ConfigurationError, match="inside the sandbox folder"):
        local("print(1)", files={"../escape.txt": "x"})

    with pytest.raises(ValueError, match="backend"):
        oq.toolkit.run_python(backend="vm")  # type: ignore[arg-type]


class FakeDocker:
    def __init__(self, returncode: int = 0, stdout: bytes = b"hi\n", stderr: bytes = b"") -> None:
        self.commands: list[list[str]] = []
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

    def __call__(self, command: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        self.commands.append(command)
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


def test_the_docker_sandbox_is_locked_down(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = FakeDocker()
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(subprocess, "run", docker)

    result = run_code("print('hi')", memory_mb=256, cpus=0.5, timeout=7)
    command = " ".join(docker.commands[0])

    assert result["stdout"] == "hi\n" and result["sandbox"] == "docker"
    for flag in ("--rm", "--init", "--network none", "--memory 256m", "--memory-swap 256m", "--cpus 0.5", "--pids-limit 128",
                 "--cap-drop ALL", "--security-opt no-new-privileges", "--read-only", "--user 65534:65534", "python:3.12-slim"):
        assert flag in command, flag

    run_code("print(1)", network=True)
    assert "--network bridge" in " ".join(docker.commands[1])


def test_docker_failures_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    monkeypatch.setattr(subprocess, "run", FakeDocker(125, b"", b"Unable to find image 'python:3.12-slim' locally"))

    with pytest.raises(oq.errors.ConfigurationError, match="docker pull python:3.12-slim"):
        run_code("print(1)")

    monkeypatch.setattr(subprocess, "run", FakeDocker(142, b"partial", b"Stopped: the program ran longer than 3 seconds."))
    stopped = run_code("while True: pass", timeout=3)
    assert stopped["timed_out"] and stopped["stdout"] == "partial"


def test_an_agent_uses_it_as_a_tool() -> None:
    fake = FakeProvider([Reply.tool("run_python", code="print(sum(range(101)))"), "The sum is 5050."])
    llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())
    result = oq.Agent(llm, tools=[oq.toolkit.run_python(backend="subprocess")]).run("Add 0 to 100.")

    [execution] = result.executions
    assert result.output == "The sum is 5050." and '"stdout": "5050' in str(execution.result.content)


@pytest.mark.skipif(not os.environ.get("OQTEST_DOCKER_IMAGE"), reason="set OQTEST_DOCKER_IMAGE to an image with Python to run Docker live")
def test_docker_live() -> None:
    image = os.environ["OQTEST_DOCKER_IMAGE"]
    python = os.environ.get("OQTEST_DOCKER_PYTHON", "python3")
    options: dict[str, Any] = {"backend": "docker", "image": image, "python": python}

    assert run_code("print(2 + 2)", timeout=30, **options)["stdout"].strip() == "4"
    assert "Read-only file system" in run_code("open('/etc/x', 'w')", timeout=30, **options)["stderr"]
    assert "name resolution" in run_code("import urllib.request\nurllib.request.urlopen('http://example.com', timeout=5)", timeout=30, **options)["stderr"]
    assert run_code("while True: pass", timeout=2, **options)["timed_out"]


def test_a_folder_of_files_is_read_again_before_every_run(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    sandbox = oq.toolkit.run_python(backend="subprocess", files=folder)
    program = "import os; print(sorted(n for n in os.listdir('.') if n.endswith('.csv')))"

    (folder / "a.csv").write_text("x\n1\n")
    first = asyncio.run(sandbox.invoke({"code": program}))
    (folder / "b.csv").write_text("x\n2\n")  # saved later, e.g. by another tool in the same run
    second = asyncio.run(sandbox.invoke({"code": program}))

    assert "['a.csv']" in first["stdout"] and "['a.csv', 'b.csv']" in second["stdout"]

    with pytest.raises(ValueError, match="not a folder"):
        oq.toolkit.run_python(backend="subprocess", files=tmp_path / "missing")

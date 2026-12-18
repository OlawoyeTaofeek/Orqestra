"""``ask_user``: the model asks a person a question and waits for the answer.

    tools=[oq.toolkit.ask_user]                                  # asks on this terminal
    tools=[oq.toolkit.ask_user(ask=send_to_whatsapp_and_wait)]   # your channel: a function (question, options) -> answer

The run waits inside the tool call, in this process, for at most ``timeout`` seconds. A run that pauses, is saved, lets
the process exit and resumes when the person answers days later needs durable runs (Stage 4); until then, use this
for answers that come within minutes. With no ``ask=`` and no terminal (a server, a notebook kernel with no input), the
tool tells the model no one can be asked, so it carries on with what it has.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from orqestra.toolkit._tool import ConfigurableTool
from orqestra.tools.decorator import FunctionTool, tool

__all__ = ["NoOneToAskError", "ask_user", "transcribe"]

Ask = Callable[[str, Sequence[str]], Any]
"""``(question, options) -> answer`` (sync or async). ``options`` is empty for a free answer."""


class NoOneToAskError(RuntimeError):
    """No person can be asked here. The message is written for the model to read."""


def _terminal(question: str, options: Sequence[str]) -> str:
    print(f"\n[the assistant asks] {question}")

    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")

    answer = input("your answer> ").strip()

    if options and answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1]

    return answer


def _make(*, ask: Ask | None = None, timeout: float = 600.0, name: str = "ask_user") -> FunctionTool[..., Any]:
    async def ask_user(question: str, options: list[str] | None = None) -> str:
        """Ask the person you are helping a question, and wait for the answer. Use it when you need a fact only
        they know or a choice only they can make; do not ask what you can find out yourself.

        Args:
            question: One clear question.
            options: Optional: the choices, when the answer is one of a few.
        """
        choices = [str(option) for option in options or []]
        handler = ask

        if handler is None:
            if not (sys.stdin and sys.stdin.isatty()):
                raise NoOneToAskError("No one can be asked right now. Carry on with what you know, and say what you assumed.")

            handler = _terminal

        if inspect.iscoroutinefunction(handler):
            answer = await handler(question, choices)
        else:
            answer = await asyncio.to_thread(handler, question, choices)

            if inspect.isawaitable(answer):
                answer = await answer

        text = str(answer or "").strip()

        return text or "(the person gave no answer)"

    return tool(ask_user, name=name, timeout=timeout, retries=0, tags=("toolkit", "human"))


ask_user = ConfigurableTool(_make, section="ask_user")
"""Ask a person and wait for the answer (the terminal by default). Your channel: ``ask_user(ask=my_function)``."""


# ============================================================================
# TRANSCRIBE
# ============================================================================

_AUDIO = (".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".webm", ".aac", ".amr")
_MAX_AUDIO_BYTES = 25_000_000


def _make_transcribe(
    *,
    model: str = "huggingface:openai/whisper-large-v3",
    folder: str | os.PathLike[str] = ".",
    language: str | None = None,
    name: str = "transcribe",
) -> FunctionTool[..., Any]:
    from orqestra.llm.media import transcribe as speech_to_text
    from orqestra.toolkit.files import FileToolError, _Folder

    place = _Folder(folder)
    engine = speech_to_text(model)

    async def transcribe(audio: str) -> str:
        """Turn a recording (a voice note, a meeting) into text.

        Args:
            audio: The audio file, relative to the folder: mp3, wav, m4a, ogg/opus (WhatsApp voice notes), flac, webm.
        """
        path = place.path(audio)

        if not path.is_file():
            raise FileToolError(f"{audio} does not exist or is not a file.")

        if path.suffix.lower() not in _AUDIO:
            raise FileToolError(f"{audio} is not an audio file this tool reads ({', '.join(_AUDIO)}).")

        if path.stat().st_size > _MAX_AUDIO_BYTES:
            raise FileToolError(f"{audio} is larger than {_MAX_AUDIO_BYTES:,} bytes; split the recording first.")

        result = await engine.ainvoke(path.read_bytes(), **({"language": language} if language else {}))

        return result.text.strip() or "(no speech was found in the recording)"

    return tool(transcribe, name=name, timeout=300.0, retries=1, max_result_chars=50_000, tags=("toolkit", "audio"))


transcribe = ConfigurableTool(_make_transcribe, section="transcribe")
"""Speech to text for audio files in a folder (Whisper on Hugging Face by default): ``transcribe(model=..., folder=...)``."""

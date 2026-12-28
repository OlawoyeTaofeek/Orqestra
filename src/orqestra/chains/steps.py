"""Steps and chains: join a template, a model, a parser, a retriever or your own function with ``>>``.

    from orqestra.chains import fn, parallel, parse, passthrough, template

    answer = (
        parallel(context=kb.retriever(k=4) >> fn(format_hits), question=passthrough())
        >> template(system="Answer from the context only.", user="Context:\\n{context}\\n\\nQuestion: {question}")
        >> llm
        >> parse()
    )
    answer.invoke("How does loss scaling work?")          # str
    await answer.ainvoke("...")                            # the same, in async code
    for text in answer.stream("..."): print(text, end="")  # the model's text as it is written

Each value flows from one step into the next. A chain runs inside the active ``RunContext`` (or the one you pass), so
its model calls count against the run's budget, and every step emits a ``chain.step`` event with its duration and,
if it failed, the error. A failing step raises its own error (a ``ProviderError`` stays a ``ProviderError``), with a
note saying which step it was.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast, overload

from pydantic import BaseModel, TypeAdapter, ValidationError

from orqestra.core.context import RunContext, emit_event
from orqestra.core.errors import StructuredOutputError, TemplateError
from orqestra.core.events import ChainCompleted, ChainStepCompleted, TextDelta
from orqestra.core.messages import BaseMessage
from orqestra.core.types import ChatResponse
from orqestra.llm.client import LLM
from orqestra.llm.streaming import run_sync

from orqestra.chains.template import Template

__all__ = [
    "Chain",
    "ChainStream",
    "Function",
    "Model",
    "Parallel",
    "Parse",
    "Passthrough",
    "Runnable",
    "Search",
    "Step",
    "SyncChainStream",
    "fn",
    "parallel",
    "parse",
    "passthrough",
    "step",
]

In = TypeVar("In")
Out = TypeVar("Out")
Next = TypeVar("Next")


@dataclass(frozen=True)
class _Done:
    """The end of a step's stream: its output."""

    value: Any


class Step(Generic[In, Out]):
    """One stage of a chain: it takes a value and returns a value.

    This is the base class of everything that can sit in a chain. You rarely create or subclass it yourself:
    ``>>`` turns a template, a model, a retriever, an agent or a function into the right ``Step`` for you.
    Joining two steps with ``>>`` gives a ``Chain``, which is itself a ``Step``, so chains nest.

    Every step can be run three ways, each in a sync and an async form:

    * ``invoke`` / ``ainvoke``: one input, one output.
    * ``batch`` / ``abatch``: many inputs at once, outputs in input order.
    * ``stream`` / ``astream``: the model's text as it is written.

    Attributes:
        name: Shown in ``chain.step`` events, in error notes and in ``repr``.
        streams: True when the step can produce text piece by piece (a model call, or a chain containing one).

    Example:
        ```python
        from orqestra.chains import fn

        shout = fn(str.upper) >> fn(lambda text: text + "!")
        shout.invoke("hello")               # 'HELLO!'
        shout.batch(["a", "b"])             # ['A!', 'B!']
        ```
    """

    name: str = "step"
    streams: bool = False  # True for a step that can produce text as it goes (a model call)

    async def _run(self, value: In) -> Out:  # pragma: no cover - every step implements it
        raise NotImplementedError

    async def _astream(self, value: In) -> AsyncIterator[str | _Done]:
        yield _Done(await self._run(value))

    # ------------------------------------------------------------------ composing
    def __rshift__(self, other: Any) -> Chain[In, Any]:
        return Chain._join(self, step(other))

    def __rrshift__(self, other: Any) -> Chain[Any, Out]:
        return Chain._join(step(other), self)

    def named(self, name: str) -> Chain[In, Out]:
        """Give this step a name of your own.

        The name appears in trace events and in the note added to errors. A named chain also stays one step when it
        is joined into a longer chain, instead of being flattened into it.

        Args:
            name: The new name.

        Returns:
            A ``Chain`` with that name. The original step is not changed.

        Example:
            ```python
            from orqestra.chains import fn

            clean = (fn(str.strip) >> fn(str.lower)).named("clean")
            clean.invoke("  Lagos ")            # 'lagos'
            ```
        """
        return Chain((self,), name=name)

    # ------------------------------------------------------------------ running
    async def ainvoke(self, input: In, *, context: RunContext | None = None) -> Out:
        """Run on one input and return the output.

        Args:
            input: The value given to the first step. What it may be depends on that step: a dict for a template,
                a string or messages for a model, a question string for a search.
            context: The ``RunContext`` to run in, for its budget, events and identity. Defaults to the context
                already active, if any.

        Returns:
            The last step's output.

        Raises:
            Exception: Whatever the failing step raised, unchanged, with a note naming the chain and the step.

        Example:
            ```python
            summary = await chain.ainvoke({"text": report})
            ```
        """
        whole: Chain[In, Out] = Chain((self,), name=self.name)
        return await whole.ainvoke(input, context=context)

    def invoke(self, input: In, *, context: RunContext | None = None) -> Out:
        """Synchronous ``ainvoke``, for scripts, web handlers and notebooks.

        Args:
            input: The value given to the first step.
            context: The ``RunContext`` to run in. Defaults to the context already active, if any.

        Returns:
            The last step's output.
        """
        return run_sync(self.ainvoke(input, context=context))

    async def abatch(
        self,
        inputs: Sequence[In],
        *,
        max_concurrency: int = 5,
        return_exceptions: bool = False,
        context: RunContext | None = None,
    ) -> list[Out | BaseException]:
        """Run many inputs concurrently and return their outputs in input order.

        Args:
            inputs: One input per run.
            max_concurrency: The most runs in progress at once. Lower it if your provider rate-limits you.
            return_exceptions: When True, a failed input puts its exception in its place and the others carry on.
                When False, the first failure is raised and the runs still in progress are cancelled.
            context: The ``RunContext`` shared by all the runs, so they draw on one budget.

        Returns:
            A list the same length as ``inputs``.

        Raises:
            ValueError: ``max_concurrency`` is less than 1.

        Example:
            ```python
            results = await chain.abatch(questions, max_concurrency=3, return_exceptions=True)
            failed = [r for r in results if isinstance(r, BaseException)]
            ```
        """
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be 1 or more.")

        gate = asyncio.Semaphore(max_concurrency)

        async def one(value: In) -> Out:
            async with gate:
                return await self.ainvoke(value, context=context)

        if return_exceptions:
            return list(await asyncio.gather(*(one(v) for v in inputs), return_exceptions=True))

        tasks = [asyncio.ensure_future(one(v)) for v in inputs]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:  # gather leaves the others running; stop them
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    def batch(
        self,
        inputs: Sequence[In],
        *,
        max_concurrency: int = 5,
        return_exceptions: bool = False,
        context: RunContext | None = None,
    ) -> list[Out | BaseException]:
        """Synchronous ``abatch``: run many inputs concurrently and return their outputs in input order.

        Args:
            inputs: One input per run.
            max_concurrency: The most runs in progress at once.
            return_exceptions: When True, a failed input puts its exception in its place instead of raising.
            context: The ``RunContext`` shared by all the runs.

        Returns:
            A list the same length as ``inputs``.

        Raises:
            ValueError: ``max_concurrency`` is less than 1.
        """
        return run_sync(
            self.abatch(inputs, max_concurrency=max_concurrency, return_exceptions=return_exceptions, context=context)
        )

    def astream(self, input: In, *, context: RunContext | None = None) -> ChainStream[Out]:
        """Stream the text of the chain's last model step as it is written.

        Steps before that model run first. Steps after it, such as ``parse``, run once its text is complete, and
        their result is available as ``stream.output``. A chain with no model step yields no text, only the output.

        Args:
            input: The value given to the first step.
            context: The ``RunContext`` to run in.

        Returns:
            A ``ChainStream``: iterate it with ``async for``. Nothing runs until you start reading.

        Example:
            ```python
            stream = chain.astream({"text": report})
            async for piece in stream:
                print(piece, end="", flush=True)
            result = stream.output              # what ainvoke would have returned
            ```
        """
        whole: Chain[In, Out] = Chain((self,), name=self.name)
        return whole.astream(input, context=context)

    def stream(self, input: In, *, context: RunContext | None = None) -> SyncChainStream[Out]:
        """Synchronous ``astream``.

        Args:
            input: The value given to the first step.
            context: The ``RunContext`` to run in.

        Returns:
            A ``SyncChainStream``: iterate it with ``for``.

        Example:
            ```python
            for piece in chain.stream({"text": report}):
                print(piece, end="", flush=True)
            ```
        """
        return SyncChainStream(self.astream(input, context=context))

    def __repr__(self) -> str:
        return self.name


class Chain(Step[In, Out]):
    """Steps run one after another, each one's output becoming the next one's input.

    You normally build a chain with ``>>`` rather than calling this class. Joining unnamed chains flattens them
    into one; a chain given a name with ``named`` stays a single step inside a longer one.

    When a model step is directly followed by ``parse(SomePydanticModel)``, the chain asks the model for that
    shape (structured output), so the answer arrives already validated where the provider supports it.

    A chain emits a ``chain.step`` event after each step and one event when the whole run ends.

    Attributes:
        steps: The steps, in order.
        name: ``"chain"`` unless you named it.
        streams: True when any step is a model call.

    Example:
        ```python
        from orqestra.chains import parse, template

        summarise = template("Summarise in one sentence:\\n{text}") >> llm >> parse()
        print(summarise.invoke({"text": report}))
        ```
    """

    def __init__(self, steps: Sequence[Step[Any, Any]], *, name: str = "chain") -> None:
        """Create a chain from a sequence of steps. ``a >> b`` is the usual way to do this.

        Args:
            steps: The steps to run, in order.
            name: The name shown in events and errors.

        Raises:
            ValueError: ``steps`` is empty.
        """
        if not steps:
            raise ValueError("A chain needs at least one step.")
        self.steps: tuple[Step[Any, Any], ...] = _link(tuple(steps))
        self.name = name
        self.streams = any(s.streams for s in self.steps)

    @classmethod
    def _join(cls, left: Step[Any, Any], right: Step[Any, Any]) -> Chain[Any, Any]:
        parts: list[Step[Any, Any]] = []
        for side in (left, right):
            # an unnamed chain is flattened; a named one stays one step (its name is in the trace)
            parts.extend(side.steps if isinstance(side, Chain) and side.name == "chain" else [side])
        return cls(parts)

    def named(self, name: str) -> Chain[In, Out]:
        """Return a copy of this chain with a name. See ``Step.named``.

        Args:
            name: The new name.

        Returns:
            A new ``Chain`` with the same steps.
        """
        return Chain(self.steps, name=name)

    async def _call(self, index: int, current: Step[Any, Any], value: Any) -> Any:
        began = time.perf_counter()
        try:
            result = await current._run(value)
        except BaseException as exc:
            self._failed(index, current, exc, began)
            raise
        emit_event(ChainStepCompleted(chain=self.name, step=current.name, index=index, duration_ms=_ms(began)))
        return result

    def _failed(self, index: int, current: Step[Any, Any], exc: BaseException, began: float) -> None:
        if isinstance(exc, Exception) and not getattr(exc, "_orqestra_chain_noted", False):
            exc.add_note(f"In chain {self.name!r}, step {index + 1} of {len(self.steps)} ({current.name}).")
            exc._orqestra_chain_noted = True  # type: ignore[attr-defined]  # only the innermost chain adds a note
        emit_event(
            ChainStepCompleted(
                chain=self.name,
                step=current.name,
                index=index,
                ok=False,
                error=f"{type(exc).__name__}: {exc}"[:500],
                duration_ms=_ms(began),
            )
        )

    async def _run(self, value: In) -> Out:
        for index, current in enumerate(self.steps):
            value = await self._call(index, current, value)
        return cast("Out", value)

    async def _astream(self, value: In) -> AsyncIterator[str | _Done]:
        last = max((i for i, s in enumerate(self.steps) if s.streams), default=None)

        if last is None:
            yield _Done(await self._run(value))
            return

        current: Any = value
        for index in range(last):
            current = await self._call(index, self.steps[index], current)

        streaming, began, final = self.steps[last], time.perf_counter(), None
        try:
            async for item in streaming._astream(current):
                if isinstance(item, _Done):
                    final = item.value
                else:
                    yield item
        except BaseException as exc:
            self._failed(last, streaming, exc, began)
            raise
        emit_event(ChainStepCompleted(chain=self.name, step=streaming.name, index=last, duration_ms=_ms(began)))

        current = final
        for index in range(last + 1, len(self.steps)):
            current = await self._call(index, self.steps[index], current)
        yield _Done(current)

    async def ainvoke(self, input: In, *, context: RunContext | None = None) -> Out:
        """Run the whole chain on one input and return the output.

        Args:
            input: The value given to the first step.
            context: The ``RunContext`` to activate for this run, so model calls count against its budget and
                events go to its listeners.

        Returns:
            The last step's output.

        Raises:
            Exception: Whatever the failing step raised, with a note naming the step.
        """
        if context is not None:
            with context.activate():
                return await self._top(input)
        return await self._top(input)

    async def _top(self, input: In) -> Out:
        began = time.perf_counter()
        try:
            result = await self._run(input)
        except BaseException as exc:
            emit_event(
                ChainCompleted(chain=self.name, steps=len(self.steps), ok=False, error=type(exc).__name__, duration_ms=_ms(began))
            )
            raise
        emit_event(ChainCompleted(chain=self.name, steps=len(self.steps), duration_ms=_ms(began)))
        return result

    def astream(self, input: In, *, context: RunContext | None = None) -> ChainStream[Out]:
        """Stream the text of the chain's last model step. See ``Step.astream``.

        Args:
            input: The value given to the first step.
            context: The ``RunContext`` to activate for this run.

        Returns:
            A ``ChainStream`` to iterate with ``async for``.
        """
        return ChainStream(self._stream_top(input, context))

    async def _stream_top(self, input: In, context: RunContext | None) -> AsyncIterator[str | _Done]:
        if context is not None:
            with context.activate():
                async for item in self._stream_body(input):
                    yield item
        else:
            async for item in self._stream_body(input):
                yield item

    async def _stream_body(self, input: In) -> AsyncIterator[str | _Done]:
        began = time.perf_counter()
        try:
            async for item in self._astream(input):
                yield item
        except BaseException as exc:
            emit_event(
                ChainCompleted(
                    chain=self.name,
                    steps=len(self.steps),
                    ok=False,
                    error=type(exc).__name__,
                    streamed=True,
                    duration_ms=_ms(began),
                )
            )
            raise
        emit_event(ChainCompleted(chain=self.name, steps=len(self.steps), streamed=True, duration_ms=_ms(began)))

    def __repr__(self) -> str:
        body = " >> ".join(repr(s) for s in self.steps)
        return f"Chain({body})" if self.name == "chain" else f"Chain[{self.name}]({body})"


# ---------------------------------------------------------------------- streams
class ChainStream(Generic[Out]):
    """The text of a chain's last model step, piece by piece, then the chain's output.

    You get one from ``chain.astream(...)``; do not create it yourself. Iterate it with ``async for`` to
    receive strings, then read ``output``. The chain runs in one background task that waits for the reader, so
    no text is produced that you have not asked for. Stopping early (``aclose()``, or cancelling the reader)
    cancels the run, and with it the model call.

    Example:
        ```python
        stream = chain.astream({"text": report})
        async for piece in stream:
            print(piece, end="")
        print(stream.output)
        ```
    """

    def __init__(self, items: AsyncIterator[str | _Done]) -> None:
        """Wrap the chain's item generator. ``chain.astream(...)`` calls this for you.

        Args:
            items: An async iterator of text pieces followed by the final output marker.
        """
        self._items = items
        self._output: Any = None
        self._done = False
        self._finished = False
        self._queue: asyncio.Queue[tuple[str, Any]] | None = None
        self._task: asyncio.Task[None] | None = None

    def __aiter__(self) -> ChainStream[Out]:
        return self

    async def _pump(self, queue: asyncio.Queue[tuple[str, Any]]) -> None:
        try:
            async for item in self._items:
                await queue.put(("item", item))
        except Exception as exc:  # noqa: BLE001 - handed to the reader, who raises it
            await queue.put(("error", exc))
            return
        await queue.put(("end", None))

    async def __anext__(self) -> str:
        if self._finished:
            raise StopAsyncIteration
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=1)  # the run waits for the reader: no text is produced unread
            self._task = asyncio.ensure_future(self._pump(self._queue))
        try:
            while True:
                kind, item = await self._queue.get()
                if kind == "end":
                    self._finished = True
                    raise StopAsyncIteration
                if kind == "error":
                    self._finished = True
                    raise item
                if isinstance(item, _Done):
                    self._output, self._done = item.value, True
                    continue
                return cast("str", item)
        except asyncio.CancelledError:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        """Stop reading, cancelling the run if it is still going.

        Call this when you leave an ``async for`` loop early.
        """
        self._finished = True
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @property
    def output(self) -> Out:
        """What ``ainvoke`` would have returned.

        Raises:
            RuntimeError: The stream has not been read to the end yet.
        """
        if not self._done:
            raise RuntimeError("The stream has not finished: read it to the end (or await collect()) before using .output.")
        return cast("Out", self._output)

    async def collect(self) -> Out:
        """Read the rest of the stream and return the output.

        The text pieces still unread are discarded.

        Returns:
            The chain's output.

        Example:
            ```python
            result = await chain.astream({"text": report}).collect()
            ```
        """
        async for _ in self:
            pass
        return self.output


class SyncChainStream(Generic[Out]):
    """``ChainStream`` for ordinary ``for`` loops, in scripts and notebooks.

    You get one from ``chain.stream(...)``. Leaving the loop early (``break``, or an error) cancels the run.

    Example:
        ```python
        stream = chain.stream({"text": report})
        for piece in stream:
            print(piece, end="")
        print(stream.output)
        ```
    """

    def __init__(self, stream: ChainStream[Out]) -> None:
        """Wrap an async ``ChainStream``. ``chain.stream(...)`` calls this for you.

        Args:
            stream: The stream to read synchronously.
        """
        self._stream = stream

    def __iter__(self) -> Iterator[str]:
        try:
            while True:
                try:
                    yield run_sync(self._stream.__anext__())
                except StopAsyncIteration:
                    return
        finally:
            if not self._stream._finished:  # the loop was left early: stop the run
                run_sync(self._stream.aclose())

    def close(self) -> None:
        """Stop reading, cancelling the run if it is still going."""
        run_sync(self._stream.aclose())

    @property
    def output(self) -> Out:
        """What ``invoke`` would have returned.

        Raises:
            RuntimeError: The stream has not been read to the end yet.
        """
        return self._stream.output

    def collect(self) -> Out:
        """Read the rest of the stream and return the output.

        Returns:
            The chain's output.
        """
        for _ in self:
            pass
        return self.output


# ---------------------------------------------------------------------- the steps
class Model(Step[Any, ChatResponse]):
    """A chain step that calls a model.

    ``template(...) >> llm`` creates one for you; use ``step(llm, temperature=0)`` to set call options.

    Input is a string, one message, a list of messages or a ``ChatRequest``. Output is the ``ChatResponse``, so
    follow it with ``parse()`` when you want the text.

    Attributes:
        llm: The ``LLM`` that is called.
        options: Keyword arguments passed to every call, such as ``temperature`` or ``max_tokens``.

    Example:
        ```python
        from orqestra.chains import parse, step

        answer = step(llm, temperature=0, max_tokens=50) >> parse()
        answer.invoke("Name the capital of Nigeria.")     # for example 'Abuja'
        ```
    """

    streams = True

    def __init__(self, llm: LLM, options: Mapping[str, Any] | None = None) -> None:
        """Create a model step.

        Args:
            llm: The model to call.
            options: Call settings passed to ``llm.achat`` and ``llm.astream``.
        """
        self.llm = llm
        self.options = dict(options or {})
        self.name = "model"

    def _prompt(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            raise TemplateError(
                "A model step got a dict. Put a template before it to turn the values into messages: "
                "template('...{question}...') >> llm."
            )
        if isinstance(value, BaseMessage):
            return [value]
        return value

    async def _run(self, value: Any) -> ChatResponse:
        return await self.llm.achat(self._prompt(value), **self.options)

    async def _astream(self, value: Any) -> AsyncIterator[str | _Done]:
        stream = self.llm.astream(self._prompt(value), **self.options)
        async for event in stream:
            if isinstance(event, TextDelta) and event.text:
                yield event.text
        yield _Done(stream.response)

    def with_options(self, **options: Any) -> Model:
        """Return a copy of this step with more call options.

        Args:
            **options: Call settings, which override those already set.

        Returns:
            A new ``Model`` step. This one is not changed.
        """
        return Model(self.llm, {**self.options, **options})

    def __repr__(self) -> str:
        shown = ", ".join(f"{k}={v!r}" for k, v in self.options.items() if k != "response_format")
        return f"model({shown})" if shown else "model"


class Search(Step[Any, list[Any]]):
    """A chain step that searches a knowledge base.

    ``kb.retriever(k=4) >> ...`` or ``step(kb, k=4)`` creates one. It works with anything that has an
    ``asearch`` method. Input is the question as a string; output is a list of hits, usually turned into prompt
    text with ``fn(format_hits)``.

    Attributes:
        source: The knowledge base or retriever.
        options: Keyword arguments passed to every search, such as ``k`` or ``mode``.

    Raises:
        TypeError: When the chain runs, if the input is not a string.

    Example:
        ```python
        from orqestra.chains import fn, step
        from orqestra.knowledge import format_hits

        context = step(kb, k=4) >> fn(format_hits)
        context.invoke("refund policy")     # numbered passages as one string
        ```
    """

    def __init__(self, source: Any, options: Mapping[str, Any] | None = None) -> None:
        """Create a search step.

        Args:
            source: Anything with ``asearch(question, **options)``.
            options: Search settings passed on every call.
        """
        self.source = source
        self.options = dict(options or {})
        self.name = "search"

    async def _run(self, value: Any) -> list[Any]:
        if not isinstance(value, str):
            raise TypeError(
                f"A search step takes the question as a string, not {type(value).__name__}. "
                "In a parallel(...), pass the question through: parallel(context=retriever >> ..., question=passthrough())."
            )
        return list(await self.source.asearch(value, **self.options))


class Runnable(Step[Any, Any]):
    """A chain step for any object with an ``ainvoke`` method, such as an ``Agent``.

    The step passes its input to ``ainvoke`` and returns the result unchanged. An agent returns an
    ``AgentResult``; a following ``parse()`` takes its ``output``.

    Attributes:
        target: The wrapped object.

    Example:
        ```python
        from orqestra.chains import parse

        research = agent >> parse()
        research.invoke("What changed in the 2024 tax reform?")
        ```
    """

    def __init__(self, target: Any) -> None:
        """Create a step around ``target``.

        Args:
            target: An object with an ``async def ainvoke(value)``. Its ``name``, if it has one, names the step.
        """
        self.target = target
        self.name = getattr(target, "name", None) or type(target).__name__.lower()

    async def _run(self, value: Any) -> Any:
        return await self.target.ainvoke(value)


class Function(Step[Any, Any]):
    """A chain step that calls your own function, sync or async.

    Make one with ``fn(...)``, or just use a function on either side of ``>>``.

    Attributes:
        function: The wrapped function. It takes one argument, the previous step's output.

    Example:
        ```python
        from orqestra.chains import fn

        words = fn(str.split) >> fn(len, name="count")
        words.invoke("how far now")         # 3
        ```
    """

    def __init__(self, function: Callable[[Any], Any], name: str | None = None) -> None:
        """Create a function step.

        Args:
            function: A sync or async callable taking one value.
            name: The step's name. Defaults to the function's name (``"lambda"`` for a lambda).
        """
        self.function = function
        label = name or str(getattr(function, "__name__", "function"))
        self.name = "lambda" if label == "<lambda>" else label

    async def _run(self, value: Any) -> Any:
        result = self.function(value)
        if isinstance(result, Awaitable):
            result = await result
        return result


class Passthrough(Step[Any, Any]):
    """A step that returns its input unchanged.

    Used inside ``parallel`` to carry the question along beside a search. Make one with ``passthrough()``.

    Example:
        ```python
        from orqestra.chains import fn, parallel, passthrough

        both = parallel(upper=fn(str.upper), original=passthrough())
        both.invoke("abc")                  # {'upper': 'ABC', 'original': 'abc'}
        ```
    """

    name = "passthrough"

    async def _run(self, value: Any) -> Any:
        return value


class Parallel(Step[Any, dict[str, Any]]):
    """Several steps run on the same input at the same time, giving a dict of their outputs by name.

    Make one with ``parallel(...)``; a plain dict next to ``>>`` also becomes one. If a branch fails, its error
    is raised.

    Attributes:
        branches: The steps, keyed by the name each output gets in the result.

    Example:
        ```python
        from orqestra.chains import fn, parallel

        stats = parallel(chars=fn(len), words=fn(lambda text: len(text.split())))
        stats.invoke("how far now")         # {'chars': 11, 'words': 3}
        ```
    """

    def __init__(self, branches: Mapping[str, Step[Any, Any]]) -> None:
        """Create a parallel step.

        Args:
            branches: Steps keyed by output name.

        Raises:
            ValueError: ``branches`` is empty.
        """
        if not branches:
            raise ValueError("parallel(...) needs at least one named step.")
        self.branches = dict(branches)
        self.name = "parallel(" + ", ".join(self.branches) + ")"

    async def _run(self, value: Any) -> dict[str, Any]:
        names = list(self.branches)
        results: list[Any] = await asyncio.gather(*(Chain((self.branches[n],), name=n)._run(value) for n in names))
        return dict(zip(names, results, strict=True))


class Parse(Step[Any, Any]):
    """A step that turns a model's answer into a value: text, JSON or a Pydantic model.

    Make one with ``parse(...)``. It accepts a string, a ``ChatResponse``, a message or an ``AgentResult``.
    For JSON output it reads a fenced code block if there is one, otherwise the text from the first ``{`` or
    ``[`` to the matching last close, then validates it with Pydantic.

    Attributes:
        output: The type to produce, or None (or ``str``) for plain text.
        native: Whether the model may be asked for this shape directly.

    Raises:
        StructuredOutputError: When the chain runs, if the answer is not valid JSON of the requested type.

    Example:
        ```python
        from orqestra.chains import parse

        parse(dict).invoke('Here you go: {"naira": 500}')     # {'naira': 500}
        ```
    """

    def __init__(self, output: Any = None, *, native: bool = True) -> None:
        """Create a parse step.

        Args:
            output: A type Pydantic can validate (a model, ``dict``, ``list[str]`` and so on), or None for text.
            native: When True and ``output`` is a Pydantic model that directly follows a model step, the model is
                asked for that shape.
        """
        self.output = output
        self.native = native
        self.name = "parse" if output in (None, str) else f"parse({getattr(output, '__name__', output)})"
        self._adapter: TypeAdapter[Any] | None = None if output in (None, str) else TypeAdapter(output)

    @property
    def structured(self) -> bool:
        """True when the model can be asked for this shape directly: ``native`` is on and ``output`` is a Pydantic model.
        """
        return self.native and isinstance(self.output, type) and issubclass(self.output, BaseModel)

    async def _run(self, value: Any) -> Any:
        text = _answer_text(value)

        if self._adapter is None:
            return text

        if (
            isinstance(value, ChatResponse)
            and value.parsed is not None
            and isinstance(self.output, type)
            and isinstance(value.parsed, self.output)
        ):
            return value.parsed

        try:
            return self._adapter.validate_json(_json_part(text))
        except (ValidationError, ValueError) as exc:
            raise StructuredOutputError(
                f"The answer is not a valid {self.name[6:-1]}: {exc}".strip(),
                text=text,
                raw_error=exc,
                response=value if isinstance(value, ChatResponse) else None,
            ) from exc


def _answer_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, ChatResponse):
        return value.text
    if isinstance(value, BaseMessage):
        return value.text
    output = getattr(value, "output", None)  # an AgentResult
    if output is not None:
        return output if isinstance(output, str) else json.dumps(output, default=str)
    return str(value)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _json_part(text: str) -> str:
    """The JSON inside an answer: a fenced block if there is one, else from the first ``{`` or ``[`` to the last
    matching close."""
    fenced = _FENCE.search(text)
    if fenced:
        return fenced.group(1).strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return text
    start = min(starts)
    end = text.rfind("}" if text[start] == "{" else "]")
    return text[start : end + 1] if end > start else text


def _link(steps: tuple[Step[Any, Any], ...]) -> tuple[Step[Any, Any], ...]:
    """A model step followed by ``parse(SomeModel)`` asks the model for that shape (structured output), so the answer
    arrives already parsed and validated by the provider where it can."""
    linked = list(steps)
    for i in range(len(linked) - 1):
        current, following = linked[i], linked[i + 1]
        if (
            isinstance(current, Model)
            and isinstance(following, Parse)
            and following.structured
            and "response_format" not in current.options
        ):
            linked[i] = current.with_options(response_format=following.output)
    return tuple(linked)


def _ms(began: float) -> float:
    return max(0.0, (time.perf_counter() - began) * 1000.0)


# ---------------------------------------------------------------------- making steps
@overload
def step(target: Step[In, Out]) -> Step[In, Out]: ...
@overload
def step(target: LLM, **options: Any) -> Model: ...
@overload
def step(target: Any, **options: Any) -> Step[Any, Any]: ...
def step(target: Any, **options: Any) -> Step[Any, Any]:
    """Turn ``target`` into a chain step.

    ``>>`` does this for you. Call ``step`` yourself to pass options, or when neither side of ``>>`` is a step
    yet (``step(retriever) >> my_function``).

    What each kind of ``target`` becomes:

    * an ``LLM``: a model call; options are call settings (``temperature=0``, ``max_tokens=300``).
    * a ``Template``: a step whose input is a dict of values, or one value if the template needs exactly one.
    * a knowledge base or retriever (anything with ``asearch``): a search; options are search settings
      (``k=4``, ``mode=``).
    * anything with ``ainvoke``, such as an ``Agent``: a call to it.
    * a dict of steps: ``parallel(**that_dict)``.
    * a function, sync or async: ``fn(function)``.

    Args:
        target: One of the objects above, or a step, which is returned unchanged.
        **options: Settings for a model or a search step only.

    Returns:
        The matching ``Step``.

    Raises:
        TypeError: ``target`` cannot be a step, or options were given for something that takes none.

    Example:
        ```python
        from orqestra.chains import parse, step

        exact = step(llm, temperature=0) >> parse()
        ```
    """
    if isinstance(target, Step):
        if options:
            raise TypeError(f"{target!r} is already a step; options can only be given when making one from a model or a search.")
        return target
    if isinstance(target, LLM):
        return Model(target, options)
    if isinstance(target, Template):
        return _TemplateStep(target)
    if isinstance(target, Mapping):
        return parallel(**target)
    if hasattr(target, "asearch"):
        return Search(target, options)
    if options:
        raise TypeError(f"Options can be given to a model or a search step, not to {type(target).__name__}.")
    if hasattr(target, "ainvoke"):
        return Runnable(target)
    if callable(target):
        return Function(target)
    raise TypeError(
        f"{type(target).__name__} cannot be a chain step. Steps are templates, models (LLM), knowledge bases or retrievers, "
        "agents, functions, parse(...) and parallel(...)."
    )


class _TemplateStep(Step[Any, list[BaseMessage]]):
    def __init__(self, prompt: Template) -> None:
        self.template = prompt
        self.name = prompt.name

    async def _run(self, value: Any) -> list[BaseMessage]:
        if isinstance(value, Mapping):
            return self.template.format(value)
        needed = self.template.variables
        if len(needed) == 1:
            return self.template.format({needed[0]: value})
        raise TemplateError(
            f"Template {self.template.name!r} needs {', '.join(needed) or 'no values'}; give it a dict, not one "
            f"{type(value).__name__}.",
            missing=needed,
            template=self.template.name,
        )

    def __repr__(self) -> str:
        return repr(self.template)


def fn(function: Callable[[Any], Any], *, name: str | None = None) -> Function:
    """Make a chain step from your own function.

    The function gets the previous step's output and returns the next step's input. It may be sync or async.

    Args:
        function: A callable taking one value.
        name: The step's name in events and errors. Defaults to the function's name.

    Returns:
        A ``Function`` step.

    Raises:
        TypeError: ``function`` is not callable.

    Example:
        ```python
        from orqestra.chains import fn

        fn(str.upper).invoke("abc")         # 'ABC'
        ```
    """
    if not callable(function):
        raise TypeError(f"fn(...) takes a function, not {type(function).__name__}.")
    return Function(function, name)


def parallel(**branches: Any) -> Parallel:
    """Run several steps on the same input at the same time and collect their outputs in a dict.

    Args:
        **branches: Anything ``step`` accepts, keyed by the name its output gets.

    Returns:
        A ``Parallel`` step.

    Raises:
        ValueError: No branches were given.

    Example:
        ```python
        from orqestra.chains import fn, parallel, parse, passthrough, template
        from orqestra.knowledge import format_hits

        rag = (
            parallel(context=kb.retriever(k=4) >> fn(format_hits), question=passthrough())
            >> template("Context:\\n{context}\\n\\nQuestion: {question}")
            >> llm
            >> parse()
        )
        rag.invoke("How do refunds work?")
        ```
    """
    return Parallel({name: step(branch) for name, branch in branches.items()})


def passthrough() -> Passthrough:
    """Make a step that returns its input unchanged, to carry a value along inside ``parallel``.

    Returns:
        A ``Passthrough`` step.
    """
    return Passthrough()


def parse(output: Any = None, *, native: bool = True) -> Parse:
    """Make a step that turns the model's answer into a value.

    * ``parse()``: the answer's text.
    * ``parse(dict)`` or ``parse(list[str])``: the JSON in the answer, validated.
    * ``parse(MyModel)``, a Pydantic model: right after a model step, the model is asked for that shape
      (structured output); elsewhere, or with ``native=False``, the JSON in the text is validated.

    Args:
        output: The type to produce, or None for text.
        native: Set to False to stop the chain asking the model for structured output.

    Returns:
        A ``Parse`` step.

    Raises:
        StructuredOutputError: When the chain runs, if the answer is not valid JSON of that shape. Its ``.text``
            holds the answer.

    Example:
        ```python
        from pydantic import BaseModel
        from orqestra.chains import parse, template

        class City(BaseModel):
            name: str
            country: str

        find = template("Which city is {landmark} in?") >> llm >> parse(City)
        find.invoke({"landmark": "Zuma Rock"}).country     # for example 'Nigeria'
        ```
    """
    return Parse(output, native=native)

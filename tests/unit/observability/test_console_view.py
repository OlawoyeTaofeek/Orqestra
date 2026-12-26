"""The live console view and the opt-in streamed-text event it relies on."""

from __future__ import annotations

import io
from typing import Any

import pytest
from rich.console import Console

import orqestra as oq
from orqestra.core.events import Event, EventBus, LLMRequestStarted, LLMTextDelta
from orqestra.observability import ConsoleView, Exporter, watch
from orqestra.testing import FakeProvider, Reply


def console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, width=160, color_system=None, force_terminal=False), buffer


def make_llm(replies: list[Any], *, priced: bool = True) -> oq.LLM:
    prices = oq.catalog.Price(input=0.15, output=0.6) if priced else None
    fake = FakeProvider(replies, prices=prices) if prices is not None else FakeProvider(replies)
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


@oq.tool
def lookup(city: str) -> str:
    """Population of a city."""
    return f"{city}: 5.6 million"


def team(llm: oq.LLM) -> oq.Agent[str]:
    helper = oq.Agent(llm, name="helper", description="Looks things up.", instructions="Use lookup.", tools=[lookup])
    return oq.Agent(llm, name="lead", instructions="Ask helper.", tools=[helper.as_tool()])


# ------------------------------------------------------------------ the opt-in event


def test_streamed_text_reaches_only_subscribers_that_name_it() -> None:
    bus = EventBus()
    everything: list[Event] = []
    texts: list[Event] = []
    bus.subscribe(everything.append)
    assert not bus.asks_for("llm.text.delta")

    bus.subscribe(texts.append, "llm.text.delta")
    assert bus.asks_for("llm.text.delta")

    bus.emit(LLMTextDelta(request_id="r", text="hi"))

    assert [e.type for e in texts] == ["llm.text.delta"] and everything == []  # recorders and exporters never see it


def test_agents_do_not_stream_or_emit_text_while_no_view_asks() -> None:
    llm = make_llm(["Hello there."])

    with llm.bus.record() as log:
        oq.Agent(llm, name="a").run("hi")

    started = [e for e in log.events if isinstance(e, LLMRequestStarted)]
    assert [e.streaming for e in started] == [False]


def test_while_a_view_watches_agents_stream_and_the_text_arrives_in_pieces() -> None:
    llm = make_llm(["Hello there, Lagos."])
    pieces: list[str] = []
    llm.bus.subscribe(lambda e: pieces.append(e.text) if isinstance(e, LLMTextDelta) else None, "llm.text.delta")

    result = oq.Agent(llm, name="a").run("hi")

    assert result.output == "Hello there, Lagos." and "".join(pieces) == "Hello there, Lagos." and len(pieces) > 1


# ------------------------------------------------------------------ the view


def test_the_view_shows_agents_model_calls_tools_and_what_passes_between_them() -> None:
    llm = make_llm([
        Reply.tool("helper", input="How many people live in Lagos?"),
        Reply.tool("lookup", city="Lagos"),  # the helper, inside the lead's run
        "Lagos has 5.6 million people.",
        "About 5.6 million people live in Lagos.",
    ])
    screen, buffer = console()

    with ConsoleView(llm, console=screen):
        result = team(llm).run("Population of Lagos?")

    out = buffer.getvalue()
    assert result.output == "About 5.6 million people live in Lagos."
    assert "lead · agent run · fake:m" in out and "Population of Lagos?" in out  # the run, its model and its input
    assert "◆ model call 1 fake:m" in out and "→ calls tools" in out and "→ answers" in out
    assert '⚙ helper {"input": "How many people live in Lagos?"}' in out  # the call, with its arguments
    assert "▶ helper starts, asked by lead" in out  # a specialist starts
    assert '⚙ lookup {"city": "Lagos"}' in out and "✓ lookup" in out and "Lagos: 5.6 million" in out  # tool output
    assert "helper » says: Lagos has 5.6 million people." in out  # streamed text, reassembled
    assert "↩ helper hands its answer back to lead" in out  # and what goes back
    assert "run completed" in out and f"· ${result.cost_usd:.5f}" in out  # the view's total is the run's cost
    lines = {line.split()[0]: line.split() for line in out.splitlines() if line.strip().startswith(("lead ", "helper "))}
    assert lines["lead"][1:3] == ["2", "1"] and lines["helper"][1:3] == ["2", "1"]  # model calls and tool calls each


def test_nested_agents_are_indented_under_the_agent_that_called_them() -> None:
    llm = make_llm([Reply.tool("helper", input="q"), Reply.tool("lookup", city="Abuja"), "x", "done"])
    screen, buffer = console()

    with ConsoleView(llm, console=screen, text=False):
        team(llm).run("q")

    lines = buffer.getvalue().splitlines()
    lead = next(line for line in lines if "lead ⚙ helper" in line)
    helper = next(line for line in lines if "helper ⚙ lookup" in line)
    assert lead.index("lead") < helper.index("helper")


def test_unknown_prices_are_reported_as_unknown_not_zero() -> None:
    llm = make_llm(["hi"], priced=False)
    screen, buffer = console()

    budget = oq.Budget(max_cost_usd=1.0, unpriced="allow")

    with ConsoleView(llm, console=screen):
        oq.Agent(llm, name="a").run("hi", context=llm.new_context(budget=budget))

    out = buffer.getvalue()
    assert "cost unknown" in out and "unpriced call" in out


def test_tool_errors_and_long_arguments_are_shown_clearly() -> None:
    @oq.tool
    def broken(note: str) -> str:
        """Always fails."""
        raise ValueError("the service is down")

    long_note = "x" * 200
    llm = make_llm([Reply.tool("broken", note=long_note), "Sorry, it failed."])
    screen, buffer = console()

    with ConsoleView(llm, console=screen, max_lines=3):
        oq.Agent(llm, name="a", tools=[broken]).run("go")

    out = buffer.getvalue()
    assert "⚙ broken" in out and '"note":' in out  # too long for the tool line, so shown as a block below it
    assert "✗ broken returned an error" in out and "the model sees it" in out


def test_the_view_can_be_switched_off_and_stops_drawing() -> None:
    llm = make_llm(["one", "two"])
    screen, buffer = console()
    view = ConsoleView(llm, console=screen)
    oq.Agent(llm, name="a").run("first")
    view.close()
    view.close()  # twice is fine
    drawn = buffer.getvalue()

    oq.Agent(llm, name="a").run("second")

    assert "first" in drawn and buffer.getvalue() == drawn and not llm.bus.asks_for("llm.text.delta")


def test_a_drawing_failure_never_breaks_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = make_llm(["fine"])
    screen, buffer = console()

    def explode(self: ConsoleView, event: object) -> None:
        raise RuntimeError("bad terminal")

    monkeypatch.setattr(ConsoleView, "_model_started", explode)

    with ConsoleView(llm, console=screen):
        result = oq.Agent(llm, name="a").run("hi")

    assert result.output == "fine" and "could not draw llm.request.started" in buffer.getvalue()


def test_any_exporter_plugs_into_the_same_seam() -> None:
    class Collect:
        wants_text = False

        def __init__(self) -> None:
            self.types: list[str] = []

        def export(self, event: Event) -> None:
            self.types.append(event.type)

        def shutdown(self) -> None:
            pass

    llm = make_llm(["hi"])
    exporter = Collect()
    assert isinstance(exporter, Exporter)

    with watch(llm, exporter):
        oq.Agent(llm, name="a").run("hi")

    assert exporter.types[0] == "run.started" and exporter.types[-1] == "run.completed"
    assert "llm.text.delta" not in exporter.types


def test_watching_something_without_a_bus_is_refused() -> None:
    with pytest.raises(TypeError, match="pass an LLM, a RunContext or an EventBus"):
        ConsoleView(object())

    with pytest.raises(ValueError, match="max_lines"):
        ConsoleView(max_lines=0)


def test_hosted_tool_calls_are_shown_and_their_cost_counted() -> None:
    from orqestra.core.usage import Usage
    from orqestra.llm.pricing import with_hosted_calls

    usage = with_hosted_calls(Usage(input_tokens=10, output_tokens=5, cost_usd=0.03), "openai", "web_search", 3)
    llm = make_llm([Reply(text="Found it.", usage=usage)])
    screen, buffer = console()

    with ConsoleView(llm, console=screen):
        result = oq.Agent(llm, name="a").run("hi")

    out = buffer.getvalue()
    assert "3 hosted web_search calls (run by fake)" in out and f"${result.cost_usd:.5f}" in out

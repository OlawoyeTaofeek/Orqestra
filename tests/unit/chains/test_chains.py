"""Chains and prompt templates: composition with ``>>``, parsing, streaming, batches, events, budgets and errors."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

import orqestra as oq
from orqestra.chains import (
    Chain,
    Model,
    fn,
    parallel,
    parse,
    passthrough,
    placeholder,
    step,
    template,
)
from orqestra.core.context import Budget, RunContext
from orqestra.core.events import EventBus
from orqestra.core.messages import AIMessage, HumanMessage, SystemMessage
from orqestra.errors import BudgetExceededError, StructuredOutputError, TemplateError
from orqestra.events import ChainCompleted, ChainStepCompleted
from orqestra.knowledge import Document, HashingEmbedder, KnowledgeBase, format_hits
from orqestra.knowledge.stores import MemoryStore
from orqestra.testing import FakeProvider, Reply


class Summary(BaseModel):
    title: str
    points: list[str]


def model(*replies: Any) -> tuple[oq.LLM, FakeProvider]:
    fake = FakeProvider(list(replies))
    return oq.LLM("fake:m", providers={"fake": fake}), fake


# ---------------------------------------------------------------------- templates
class TestTemplate:
    def test_single_text_is_one_user_message(self) -> None:
        prompt = template("Summarise: {text}")
        assert prompt.variables == ("text",)
        [message] = prompt.format(text="a report")
        assert isinstance(message, HumanMessage) and message.text == "Summarise: a report"

    def test_system_and_user(self) -> None:
        messages = template(system="You are {persona}.", user="{question}").format(persona="kind", question="Hi?")
        assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
        assert [m.text for m in messages] == ["You are kind.", "Hi?"]

    def test_variables_in_order_without_repeats(self) -> None:
        assert template(system="{a} {b}", user="{b} {c} {a}").variables == ("a", "b", "c")

    def test_doubled_braces_are_literal(self) -> None:
        [message] = template('Reply as JSON like {{"answer": "{example}"}}').format(example="yes")
        assert message.text == 'Reply as JSON like {"answer": "yes"}'

    @pytest.mark.parametrize("text", ['JSON {"a": 1}', "{0}", "{a.b}", "{a!r}", "{}", "half {open", "half close}"])
    def test_malformed_placeholders_are_refused_with_advice(self, text: str) -> None:
        with pytest.raises(TemplateError, match=r"\{\{"):
            template(text)

    def test_values_are_inserted_verbatim(self) -> None:
        # a value that looks like a placeholder is not filled again (no injection through values)
        [message] = template("Q: {question}").format(question="{secret} {{x}}")
        assert message.text == "Q: {secret} {{x}}"

    def test_missing_value_names_what_is_missing_and_given(self) -> None:
        with pytest.raises(TemplateError) as caught:
            template(system="{persona}", user="{question}").format(question="hi")
        assert caught.value.missing == ("persona",)
        assert "persona" in str(caught.value) and "question" in str(caught.value)

    def test_extra_values_are_ignored(self) -> None:
        assert template("{a}").text(a="1", b="2") == "1"

    def test_partial_fills_some_values_now(self) -> None:
        prompt = template(system="You answer in {language}.", user="{question}").partial(language="Yoruba")
        assert prompt.variables == ("question",)
        assert prompt.format(question="Báwo ni?")[0].text == "You answer in Yoruba."

    def test_partial_is_a_new_template(self) -> None:
        base = template("{a} {b}")
        base.partial(a="1")
        assert base.variables == ("a", "b")

    def test_values_are_converted_with_str(self) -> None:
        assert template("{n} items, {ok}").text(n=3, ok=True) == "3 items, True"

    def test_message_list_and_placeholder_slot(self) -> None:
        prompt = template(
            system="Be brief.",
            messages=[placeholder("history"), ("user", "{question}")],
        )
        messages = prompt.format(question="And now?", history=[oq.user("Hi"), oq.assistant("Hello")])
        assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]

    def test_placeholder_accepts_one_message(self) -> None:
        prompt = template(messages=[placeholder("note")])
        assert [m.text for m in prompt.format(note=oq.user("x"))] == ["x"]

    def test_optional_placeholder_may_be_left_out(self) -> None:
        prompt = template(messages=[placeholder("history", optional=True), ("user", "{q}")])
        assert prompt.variables == ("q",)
        assert len(prompt.format(q="x")) == 1

    def test_required_placeholder_must_be_given(self) -> None:
        with pytest.raises(TemplateError, match="history"):
            template(messages=[placeholder("history"), ("user", "{q}")]).format(q="x")

    def test_placeholder_refuses_plain_text(self) -> None:
        with pytest.raises(TemplateError, match="message"):
            template(messages=[placeholder("history")]).format(history="not messages")

    def test_unknown_role_is_refused(self) -> None:
        with pytest.raises(TemplateError, match="role"):
            template(messages=[("narrator", "x")])

    def test_empty_template_is_refused(self) -> None:
        with pytest.raises(TemplateError):
            template()

    def test_text_joins_messages(self) -> None:
        assert template("Hello {name}").text(name="Ada") == "Hello Ada"

    def test_name_shows_in_repr(self) -> None:
        assert "summarise" in repr(template("{x}").named("summarise"))

    def test_template_error_is_a_value_error(self) -> None:
        assert issubclass(TemplateError, ValueError)


# ---------------------------------------------------------------------- composition
class TestCompose:
    def test_template_model_parse(self) -> None:
        llm, fake = model("A short summary.")
        chain = template("Summarise: {text}") >> llm >> parse()
        assert chain.invoke({"text": "report"}) == "A short summary."
        request = fake.requests[0]
        assert request.messages[-1].text == "Summarise: report"

    def test_template_with_one_variable_takes_a_bare_value(self) -> None:
        llm, _ = model("ok")
        assert (template("Q: {question}") >> llm >> parse()).invoke("why?") == "ok"

    def test_template_with_two_variables_needs_a_dict(self) -> None:
        llm, _ = model("ok")
        with pytest.raises(TemplateError, match="dict"):
            (template("{a} {b}") >> llm).invoke("x")

    def test_model_alone_returns_chat_response(self) -> None:
        llm, _ = model("hello", "hello")
        response = (step(llm) >> parse()).invoke("hi")
        assert response == "hello"
        assert step(llm).invoke("hi").text == "hello"

    def test_model_refuses_a_dict_with_advice(self) -> None:
        llm, fake = model("never")
        with pytest.raises(TemplateError, match="template"):
            (fn(lambda x: {"a": x}) >> llm).invoke("x")
        assert fake.requests == []  # refused before any call

    def test_unnamed_chains_flatten(self) -> None:
        llm, _ = model("x")
        chain = (template("{a}") >> llm) >> parse()
        assert len(chain.steps) == 3

    def test_named_chain_stays_one_step(self) -> None:
        llm, _ = model("x")
        inner = (template("{a}") >> llm).named("ask")
        chain = inner >> parse()
        assert len(chain.steps) == 2 and "ask" in repr(chain)

    def test_function_on_the_left(self) -> None:
        chain = (lambda x: x * 2) >> fn(lambda x: x + 1)
        assert chain.invoke(3) == 7

    def test_dict_becomes_parallel(self) -> None:
        chain = fn(str.upper) >> {"loud": passthrough(), "length": len}
        assert chain.invoke("abc") == {"loud": "ABC", "length": 3}

    def test_async_function(self) -> None:
        async def double(x: int) -> int:
            await asyncio.sleep(0)
            return x * 2

        assert (fn(double) >> fn(lambda x: x + 1)).invoke(4) == 9

    def test_options_on_a_model_step(self) -> None:
        llm, fake = model("x")
        (template("{q}") >> step(llm, temperature=0, max_tokens=50)).invoke("hi")
        assert fake.requests[0].temperature == 0 and fake.requests[0].max_tokens == 50

    def test_options_only_for_models_and_searches(self) -> None:
        with pytest.raises(TypeError):
            step(len, k=3)
        with pytest.raises(TypeError):
            step(passthrough(), k=3)

    def test_unknown_object_is_refused(self) -> None:
        with pytest.raises(TypeError, match="cannot be a chain step"):
            step(42)

    def test_runnable_with_ainvoke(self) -> None:
        class Echo:
            name = "echo"

            async def ainvoke(self, value: str) -> str:
                return value + "!"

        assert (fn(str.strip) >> Echo()).invoke(" hi ") == "hi!"

    def test_empty_chain_is_refused(self) -> None:
        with pytest.raises(ValueError):
            Chain(())

    def test_parallel_needs_a_branch(self) -> None:
        with pytest.raises(ValueError):
            parallel()

    def test_parallel_runs_branches_at_once(self) -> None:
        started: list[str] = []

        async def slow(name: str) -> Any:
            async def run(_: Any) -> str:
                started.append(name)
                await asyncio.sleep(0.05)
                return name

            return run

        async def go() -> dict[str, Any]:
            chain = parallel(a=fn(await slow("a")), b=fn(await slow("b")), c=fn(await slow("c")))
            began = asyncio.get_running_loop().time()
            result = await chain.ainvoke(None)
            assert asyncio.get_running_loop().time() - began < 0.14
            return result

        assert asyncio.run(go()) == {"a": "a", "b": "b", "c": "c"}


# ---------------------------------------------------------------------- parse
class TestParse:
    def test_native_structured_output_after_a_model(self) -> None:
        llm, fake = model('{"title": "T", "points": ["a", "b"]}')
        chain = template("Summarise {text}") >> llm >> parse(Summary)
        assert chain.invoke({"text": "x"}) == Summary(title="T", points=["a", "b"])
        assert isinstance(chain.steps[1], Model) and chain.steps[1].options["response_format"] is Summary
        assert fake.requests[0].response_format is not None

    def test_native_off_parses_the_text(self) -> None:
        llm, fake = model('Here you go:\n```json\n{"title": "T", "points": []}\n```')
        chain = template("{x}") >> llm >> parse(Summary, native=False)
        assert chain.invoke("x") == Summary(title="T", points=[])
        assert fake.requests[0].response_format is None or fake.requests[0].response_format.type == "text"

    def test_json_in_surrounding_text(self) -> None:
        assert parse(dict).invoke('Sure! {"a": 1, "b": [2]} Hope that helps.') == {"a": 1, "b": [2]}

    def test_json_list(self) -> None:
        assert parse(list[str]).invoke('The answer: ["x", "y"]') == ["x", "y"]

    def test_invalid_json_raises_with_the_text(self) -> None:
        with pytest.raises(StructuredOutputError) as caught:
            parse(Summary).invoke("I cannot do that.")
        assert caught.value.text == "I cannot do that."

    def test_wrong_shape_raises(self) -> None:
        with pytest.raises(StructuredOutputError):
            parse(Summary).invoke('{"title": 3}')

    def test_text_of_messages_and_results(self) -> None:
        assert parse().invoke(oq.assistant("hi")) == "hi"

        class Result:
            output = "done"

        assert parse().invoke(Result()) == "done"

    def test_parse_str_is_text(self) -> None:
        assert parse(str).invoke("plain") == "plain"


# ---------------------------------------------------------------------- streaming
class TestStream:
    def test_stream_yields_model_text_then_output(self) -> None:
        llm, _ = model("streamed words here")
        chain = template("{q}") >> llm >> parse() >> fn(str.upper)
        stream = chain.stream("hi")
        pieces = list(stream)
        assert "".join(pieces) == "streamed words here" and len(pieces) > 1
        assert stream.output == "STREAMED WORDS HERE"

    def test_async_stream_and_collect(self) -> None:
        llm, _ = model("abc def")

        async def go() -> tuple[list[str], Any]:
            chain = template("{q}") >> llm >> parse()
            stream = chain.astream("hi")
            pieces = [piece async for piece in stream]
            return pieces, stream.output

        pieces, output = asyncio.run(go())
        assert "".join(pieces) == "abc def" and output == "abc def"

    def test_output_before_the_end_is_an_error(self) -> None:
        llm, _ = model("x")
        with pytest.raises(RuntimeError, match="not finished"):
            _ = (template("{q}") >> llm).stream("hi").output

    def test_chain_without_a_model_streams_nothing(self) -> None:
        stream = fn(str.upper).stream("abc")
        assert list(stream) == [] and stream.output == "ABC"

    def test_streamed_structured_output(self) -> None:
        llm, _ = model('{"title": "T", "points": ["p"]}')
        stream = (template("{q}") >> llm >> parse(Summary)).stream("x")
        assert stream.collect() == Summary(title="T", points=["p"])

    def test_leaving_the_loop_early_stops_the_run(self) -> None:
        llm, _ = model("many words in this answer")
        stream = (template("{q}") >> llm).stream("x")
        for _ in stream:
            break
        assert stream._stream._finished and stream._stream._task is None

    def test_context_holds_across_sync_stream_pieces(self) -> None:
        seen: list[Any] = []
        llm, _ = model("several pieces of text")
        context = RunContext()

        def check(value: Any) -> Any:
            from orqestra.core.context import current_run_context

            seen.append(current_run_context())
            return value

        list((fn(check) >> template("{q}") >> llm >> parse() >> fn(check)).stream("x", context=context))
        assert seen == [context, context]

    def test_stream_error_propagates_with_a_note(self) -> None:
        llm, _ = model(Reply(error=oq.errors.ProviderError("down")))
        with pytest.raises(oq.errors.ProviderError) as caught:
            list((template("{q}") >> llm).stream("x"))
        assert any("step 2" in note for note in caught.value.__notes__)


# ---------------------------------------------------------------------- batch
class TestBatch:
    def test_batch_keeps_input_order(self) -> None:
        chain = fn(lambda x: x * 10)
        assert chain.batch([1, 2, 3]) == [10, 20, 30]

    def test_batch_limits_concurrency(self) -> None:
        running = 0
        peak = 0

        async def work(x: int) -> int:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return x

        assert fn(work).batch(list(range(10)), max_concurrency=3) == list(range(10))
        assert peak == 3

    def test_batch_returns_exceptions_in_place(self) -> None:
        def risky(x: int) -> int:
            if x == 2:
                raise ValueError("two")
            return x

        results = fn(risky).batch([1, 2, 3], return_exceptions=True)
        assert results[0] == 1 and isinstance(results[1], ValueError) and results[2] == 3

    def test_batch_raises_the_first_failure(self) -> None:
        def risky(x: int) -> int:
            raise ValueError(str(x))

        with pytest.raises(ValueError):
            fn(risky).batch([1, 2])

    def test_batch_concurrency_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            fn(str).batch(["a"], max_concurrency=0)

    def test_batch_of_model_calls(self) -> None:
        llm, _ = model("one", "two")
        assert sorted((template("{q}") >> llm >> parse()).batch(["a", "b"])) == ["one", "two"]


# ---------------------------------------------------------------------- errors, events, budgets
class TestRunBehaviour:
    def test_step_error_keeps_its_type_and_gets_a_note(self) -> None:
        def broken(_: Any) -> Any:
            raise KeyError("nope")

        with pytest.raises(KeyError) as caught:
            (fn(str.upper) >> fn(broken)).named("pipeline").invoke("x")
        assert caught.value.__notes__ == ["In chain 'pipeline', step 2 of 2 (broken)."]

    def test_only_the_innermost_chain_adds_a_note(self) -> None:
        def broken(_: Any) -> Any:
            raise KeyError("nope")

        inner = (fn(str.upper) >> fn(broken)).named("inner")
        with pytest.raises(KeyError) as caught:
            (fn(str.strip) >> inner).invoke("x")
        assert len(caught.value.__notes__) == 1 and "inner" in caught.value.__notes__[0]

    def test_events_for_each_step_and_the_chain(self) -> None:
        bus = EventBus()
        log = bus.record()
        llm, _ = model("answer")
        chain = (template("{q}") >> llm >> parse()).named("qa")
        chain.invoke("hi", context=RunContext(bus=bus))
        steps = [e for e in log if isinstance(e, ChainStepCompleted)]
        assert [(e.chain, e.index, e.ok) for e in steps] == [("qa", 0, True), ("qa", 1, True), ("qa", 2, True)]
        assert all(e.duration_ms is not None for e in steps)
        [done] = [e for e in log if isinstance(e, ChainCompleted)]
        assert done.chain == "qa" and done.steps == 3 and done.ok and not done.streamed

    def test_failed_step_event(self) -> None:
        bus = EventBus()
        log = bus.record()

        def broken(_: Any) -> Any:
            raise ValueError("bad value")

        with pytest.raises(ValueError):
            fn(broken).named("c").invoke("x", context=RunContext(bus=bus))
        [failed] = [e for e in log if isinstance(e, ChainStepCompleted)]
        assert not failed.ok and failed.error is not None and "bad value" in failed.error
        [done] = [e for e in log if isinstance(e, ChainCompleted)]
        assert not done.ok and done.error == "ValueError"

    def test_streamed_chain_event(self) -> None:
        bus = EventBus()
        log = bus.record()
        llm, _ = model("x")
        list((template("{q}") >> llm).stream("hi", context=RunContext(bus=bus)))
        [done] = [e for e in log if isinstance(e, ChainCompleted)]
        assert done.streamed

    def test_budget_applies_to_model_calls_in_the_chain(self) -> None:
        llm, fake = model("one", "two", "three")
        chain = template("{q}") >> llm >> parse() >> template("Improve: {draft}") >> llm >> parse()
        with pytest.raises(BudgetExceededError):
            chain.invoke("x", context=RunContext(budget=Budget(max_llm_calls=1)))
        assert len(fake.requests) == 1

    def test_repr_shows_the_pipeline(self) -> None:
        llm, _ = model("x")
        assert "model" in repr(template("{q}") >> llm >> parse())


# ---------------------------------------------------------------------- search and RAG
@pytest.fixture
def kb() -> KnowledgeBase:
    base = KnowledgeBase("papers", embedder=HashingEmbedder(), store=MemoryStore())
    base.add(
        [
            Document(
                "Loss scaling multiplies the loss so small gradients do not underflow in half precision.",
                source="mpt.pdf",
                title="Mixed Precision",
                metadata={},
            ),
            Document(
                "A master copy of the weights is kept in single precision and updated each step.",
                source="mpt.pdf#2",
                title="Mixed Precision",
                metadata={},
            ),
            Document("Kola Market opens at eight in the morning.", source="shop.md", metadata={}),
        ]
    )
    return base


class TestSearch:
    def test_knowledge_base_is_a_step(self, kb: KnowledgeBase) -> None:
        hits = step(kb, k=2).invoke("Why does loss scaling help?")
        assert len(hits) == 2 and "Loss scaling" in hits[0].text

    def test_search_wants_a_string(self, kb: KnowledgeBase) -> None:
        with pytest.raises(TypeError, match="passthrough"):
            step(kb).invoke({"question": "x"})

    def test_rag_chain(self, kb: KnowledgeBase) -> None:
        llm, fake = model("Loss scaling keeps small gradients from underflowing [1].")
        rag = (
            parallel(context=step(kb, k=2) >> fn(format_hits), question=passthrough())
            >> template(system="Answer from the context only.", user="Context:\n{context}\n\nQuestion: {question}")
            >> llm
            >> parse()
        )
        assert rag.invoke("Why does loss scaling help?").endswith("[1].")
        sent = fake.requests[0].messages[-1].text
        assert "[1] Mixed Precision" in sent and "Question: Why does loss scaling help?" in sent

    def test_format_hits(self, kb: KnowledgeBase) -> None:
        text = format_hits(kb.search("master copy of weights", k=1), max_chars=20)
        assert text.startswith("[1] Mixed Precision\n") and text.endswith(" ...")

    def test_format_hits_empty(self) -> None:
        assert format_hits([]) == ""

"""Live smoke test for one provider and model. Run it after adding credit.

Script:    python scripts/live_check.py huggingface:meta-llama/Llama-3.3-70B-Instruct
Notebook:  from live_check import check
           await check("huggingface:meta-llama/Llama-3.3-70B-Instruct")

Other kinds:   python scripts/live_check.py --kind embedding huggingface:BAAI/bge-m3
               python scripts/live_check.py --kind image huggingface:black-forest-labs/FLUX.1-dev
               (kinds: embedding, image, video, tts, stt; stt needs --audio path/to/file.wav)
               Model ids are examples: use one your account can reach.

List what a provider serves right now:   python scripts/live_check.py --list huggingface
                                         (prints the count, the first 15 ids and the first raw entry: paste it back if a field looks wrong)

Each check prints PASS, SKIP or FAIL with the reason, so one failing feature does not hide the others.
Keys are read from the environment or a .env file (HF_TOKEN, DASHSCOPE_API_KEY, GEMINI_API_KEY, ...).
It makes 7 to 9 small calls; the total cost is a fraction of a cent on most models.
"""

from __future__ import annotations

import asyncio
import sys
import time

from pydantic import BaseModel

import orqestra as oq

try:
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent.parent / "src" / ".env")  # never overrides a key that is already set
except ImportError:  # python-dotenv is optional here
    pass

try:  # trust what the operating system trusts: antivirus and office proxies that scan HTTPS need this
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass


# Room for models that think first: with a small limit they spend it all on thinking and the answer is empty.
ANSWER_LIMIT = 1500


class City(BaseModel):
    name: str
    country: str


@oq.tool
def get_temperature(city: str) -> str:
    """Current temperature in a city, in degrees Celsius."""
    return f"{city}: 27 C"


def report(name: str, status: str, detail: str = "") -> None:
    print(f"  {status:<5} {name}" + (f"  ({detail})" if detail else ""))


async def check(model: str, *, vision: bool = False) -> dict[str, str]:
    """Run the checks against ``provider:model`` and return {check: PASS | FAIL | SKIP}."""
    print(f"\n{model}")
    llm = oq.LLM(model)
    results: dict[str, str] = {}

    async def run(name: str, fn):  # type: ignore[no-untyped-def]
        started = time.perf_counter()

        try:
            detail = await fn()
            results[name] = "PASS"
            report(name, "PASS", f"{detail}, {time.perf_counter() - started:.1f}s")
        except Exception as error:  # noqa: BLE001 - a live check reports every failure kind
            results[name] = "FAIL"
            report(name, "FAIL", f"{type(error).__name__}: {str(error)[:200]}")

    async def plain() -> str:
        r = await llm.achat("Reply with exactly one word: pong", max_tokens=ANSWER_LIMIT)
        assert r.text.strip(), "empty answer"
        return f"{r.text.strip()!r}, cost ${r.cost_usd}"

    async def streaming() -> str:
        stream = llm.astream("Explain in about 120 words how rain forms.", max_tokens=ANSWER_LIMIT)
        pieces = [t async for t in stream.text()]
        assert len(pieces) > 1, "the answer arrived as one piece, not a stream"
        final = stream.response
        return f"{len(pieces)} pieces, finish={final.finish_reason}"

    async def tools() -> str:
        r = await llm.achat("What is the temperature in Lagos? Use the tool.", tools=[get_temperature], max_tokens=ANSWER_LIMIT)
        assert r.has_tool_calls, f"no tool call; the model said {r.text[:60]!r}"
        call = r.tool_calls[0]
        return f"called {call.name}({call.arguments})"

    async def tool_loop() -> str:
        loop = oq.ToolLoop(llm, [get_temperature], max_steps=4)
        result = await loop.arun("Use the tool to get the temperature in Lagos and in Accra, then compare them.", max_tokens=ANSWER_LIMIT)
        assert len(result.executions) >= 2, f"expected two tool calls, got {len(result.executions)}"
        assert result.text.strip(), "no final answer"
        return f"{len(result.steps)} steps, {len(result.executions)} tool calls"

    async def structured() -> str:
        r = await llm.achat("Give one African capital city.", response_format=City, max_tokens=ANSWER_LIMIT)
        assert isinstance(r.parsed, City)
        return f"{r.parsed.name}, {r.parsed.country}"

    async def usage() -> str:
        r = await llm.achat("Say hi.", max_tokens=ANSWER_LIMIT)
        u = r.usage
        assert u.input_tokens and u.output_tokens, f"token counts missing: {u}"
        return f"in={u.input_tokens} out={u.output_tokens}"

    await run("chat", plain)
    await run("streaming", streaming)
    await run("tool call", tools)
    await run("tool loop", tool_loop)
    await run("structured output", structured)
    await run("usage and tokens", usage)

    passed = sum(v == "PASS" for v in results.values())
    print(f"  {passed}/{len(results)} passed")
    return results


async def show_models(name: str) -> None:
    """Print what ``name`` says it can serve right now (needs its key)."""
    provider = oq.providers.get_provider_factory(name)()  # type: ignore[call-arg]
    listings = await provider.alist_models()  # type: ignore[attr-defined]
    print(f"\n{name}: {len(listings)} models")

    for listing in listings[:15]:
        offers = f"  ({len(listing.offers)} backends)" if listing.offers else ""
        print("  ", listing.id, offers)

    if listings:
        print("\nfirst entry as sent by the service:\n", listings[0].raw)


async def check_kind(kind: str, model: str, audio: str | None = None) -> str:
    """One small call for a non-chat kind. Returns PASS, FAIL or SKIP and prints the reason."""
    print(f"\n{kind}: {model}")
    started = time.perf_counter()

    try:
        if kind == "embedding":
            r = await oq.embed(model).ainvoke(["pong", "ping"])
            assert len(r.embeddings) == 2 and len(r.embeddings[0]) > 1, "wrong shape"
            detail = f"{len(r.embeddings)} vectors of {len(r.embeddings[0])} numbers, cost {r.cost_usd}"
        elif kind == "image":
            r = await oq.image(model).ainvoke("a small red circle on a white background")
            path = r.save(f"live_check_image{r.extension}")
            detail = f"{r.media_type}, {len(r.data)} bytes saved to {path}"
        elif kind == "video":
            r = await oq.video(model).ainvoke("a small red ball rolling")
            path = r.save(f"live_check_video{r.extension}")
            detail = f"{r.media_type}, {len(r.data)} bytes saved to {path}"
        elif kind == "tts":
            r = await oq.speak(model).ainvoke("Good morning")
            path = r.save(f"live_check_speech{r.extension}")
            detail = f"{r.media_type}, {len(r.data)} bytes saved to {path}"
        elif kind == "stt":
            if not audio:
                print("  SKIP  pass --audio path/to/file.wav")
                return "SKIP"

            r = await oq.transcribe(model).ainvoke(audio)
            detail = f"{r.text[:80]!r}"
        else:
            raise SystemExit(f"Unknown kind '{kind}'. Use embedding, image, video, tts or stt.")

        print(f"  PASS  {detail}  ({time.perf_counter() - started:.1f}s)")

        return "PASS"
    except oq.errors.UnsupportedFeatureError as error:
        print(f"  SKIP  {error}")

        return "SKIP"
    except Exception as error:  # noqa: BLE001 - report every failure kind
        print(f"  FAIL  {type(error).__name__}: {str(error)[:300]}")

        return "FAIL"


if __name__ == "__main__":
    models = sys.argv[1:]

    if models[:1] == ["--kind"] and len(models) >= 3:
        audio_path = models[models.index("--audio") + 1] if "--audio" in models else None
        asyncio.run(check_kind(models[1], models[2], audio_path))
        sys.exit(0)

    if models[:1] == ["--list"]:
        for name in models[1:]:
            asyncio.run(show_models(name))

        sys.exit(0)

    if not models:
        sys.exit("Usage: python scripts/live_check.py provider:model [provider:model ...]")

    async def main() -> None:
        for m in models:
            await check(m)

    asyncio.run(main())

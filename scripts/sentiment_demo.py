"""Sentiment classification across Anthropic, OpenAI and Together, with routing, cost and fallback.

    uv run python scripts/sentiment_demo_v2.py

Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and TOGETHER_API_KEY in the environment or a .env file.
Works with the SDK as it was before the regex update; it uses only fields that are never ``None``.

Together's regex is passed in ``provider_options`` (sent to Together only). Claude and OpenAI are asked for one word
by the prompt. Every model returns plain text.
"""

from __future__ import annotations

from dotenv import load_dotenv

import orqestra as oq

load_dotenv()

SYSTEM = (
    "You are an AI-powered expert specializing in classifying sentiment. You will be provided with a text, "
    "and your task is to classify its sentiment as positive, neutral, or negative. "
    "Answer with that single lowercase word and nothing else."
)

llm = oq.LLM(
    models=[
        oq.Model("anthropic:claude-haiku-5-5", id="claude", max_tokens=200, reasoning="off"),
        oq.Model("openai:gpt-4o-mini", id="openai", max_tokens=200),
        oq.Model(
            "together:meta-llama/Llama-3.3-70B-Instruct-Turbo",
            id="together",
            max_tokens=2000,
            provider_options={"together": {"response_format": {"type": "regex", "pattern": "(positive|neutral|negative)"}}},
        ),
    ],
    routing=oq.Routing(strategy="cost"),  # cheapest model first
    retry=oq.Retry(max_attempts=2),
    fallback=oq.Fallback(order="priority", cooldown=60),  # if it fails, the next one answers
)

for text in ("Wow. I loved the movie!", "It was fine, nothing special.", "Worst two hours of my life."):
    r = llm.chat(text, system=SYSTEM)
    tried = [f"{a.model} ({a.kind}: {'ok' if a.ok else a.error_type})" for a in r.attempts]
    why = r.routing.reason if r.routing else ""

    print(f"{text!r}")
    print(f"   answer    : {r.text.strip()}")
    print(f"   answered by: {r.provider} / {r.model}")
    print(f"   cost      : ${r.cost_usd}")
    print(f"   why first : {why}")
    print(f"   tried     : {' -> '.join(tried)}")
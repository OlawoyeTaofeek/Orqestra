"""Ask a model a question, and see what the answer cost.

    python examples/01_basic_chat.py
    python examples/01_basic_chat.py gemini:gemini-3.5-flash-lite
"""

import sys

import orqestra as oq


def main(llm: oq.LLM) -> None:
    answer = llm.chat("In one sentence, what is an API?")

    print(answer.text)
    cost = "unknown" if answer.cost_usd is None else f"${answer.cost_usd:.6f}"  # None: the price is not known
    print(f"\n{answer.model} | {answer.usage.total_tokens} tokens | {cost} | {answer.latency_ms:.0f} ms")

    # A model remembers nothing between calls: send the earlier messages again.
    history = [
        oq.system("You are a friendly shop assistant. Answer in one short sentence."),
        oq.user("My name is Amaka and I sell shoes."),
    ]
    history.append(llm.chat(history).message)
    history.append(oq.user("What do I sell?"))

    print("\n" + llm.chat(history).text)


if __name__ == "__main__":
    main(oq.LLM(sys.argv[1] if len(sys.argv) > 1 else "openai:gpt-4o-mini"))

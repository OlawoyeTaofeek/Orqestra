"""Show the answer while the model is still writing it.

    python examples/02_streaming.py
    python examples/02_streaming.py together:deepseek-ai/DeepSeek-V4.1-Flash
"""

import sys

import orqestra as oq


def main(llm: oq.LLM) -> None:
    # Models that think first spend max_tokens on thinking too, so leave room.
    stream = llm.stream("Explain in about 60 words why rice prices change during the year.", max_tokens=1500)

    for piece in stream.text():
        print(piece, end="", flush=True)

    answer = stream.response  # complete once the stream has ended
    cost = "unknown" if answer.cost_usd is None else f"${answer.cost_usd:.6f}"
    print(f"\n\nfinished: {answer.finish_reason} | {cost}")


if __name__ == "__main__":
    main(oq.LLM(sys.argv[1] if len(sys.argv) > 1 else "openai:gpt-4o-mini"))

"""Use several models: the cheapest first, another one when it fails, and a limit on what you spend.

    python examples/05_routing_and_budget.py

Needs the keys of the models below. Change the list to the ones you have.
"""

import orqestra as oq

MODELS = [
    oq.Model("openai:gpt-4o-mini", id="openai"),
    oq.Model("gemini:gemini-3.5-flash-lite", id="gemini"),
    oq.Model("together:deepseek-ai/DeepSeek-V4.1-Flash", id="together", max_tokens=1500),
]


def main(llm: oq.LLM) -> None:
    run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.01, max_llm_calls=3))

    try:
        for country in ("Nigeria", "Kenya", "Ghana", "Senegal", "Egypt"):
            answer = llm.chat(f"Name one popular food in {country}. Name only.", context=run)
            tried = " -> ".join(f"{a.provider} {'ok' if a.ok else a.error_type}" for a in answer.attempts)
            print(f"{country:<8} {answer.text.strip():<20} {tried}")
    except oq.BudgetExceededError as error:
        print("Stopped:", error)

    spent = run.usage.cost_usd
    print("Spent:", "unknown" if spent is None else f"${spent:.6f}")


if __name__ == "__main__":
    main(
        oq.LLM(
            models=MODELS,
            routing=oq.Routing(strategy="cost"),  # the cheapest for each question goes first
            retry=oq.Retry(max_attempts=2),  # a busy model gets a second try
            fallback=oq.Fallback(cooldown=60),  # a broken model is skipped for a minute
        )
    )

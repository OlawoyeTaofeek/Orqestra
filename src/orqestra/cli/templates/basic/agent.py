"""Entry point for `orqestra run agent.py`. The CLI looks for a module-level `agent`."""
import orqestra as oq

agent = oq.Agent(
    model="openai:gpt-4o",
    instructions="You are a helpful assistant.",
    tools=[],
)

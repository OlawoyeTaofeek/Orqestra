"""Agents: a model with instructions, tools, limits and memory; teams of agents that hand work to each other.

>>> agent = oq.Agent("openai:gpt-4o-mini", instructions="Be brief.", tools=[find_order])
>>> agent.run("Where is ORD-1001?").output
"""

from orqestra.agents.agent import Agent, AgentStream, Handoff, SyncAgentStream, handoff
from orqestra.agents.loop import AgentItem
from orqestra.agents.result import AgentResult, AgentStep, HandoffRecord
from orqestra.agents.session import History

__all__ = [
    "Agent",
    "AgentItem",
    "AgentResult",
    "AgentStep",
    "AgentStream",
    "Handoff",
    "HandoffRecord",
    "History",
    "SyncAgentStream",
    "handoff",
]

"""Orqestra: one Python SDK for many AI models, with tools, budgets and safety built in.

>>> import orqestra as oq
>>> oq.LLM("openai:gpt-4o-mini").chat("Say hello in Yoruba").text

The names you use every day are here. Everything else is in a module with a clear name: ``oq.errors``, ``oq.events``,
``oq.messages``, ``oq.testing`` ... (the full list is in ``docs/api.md``).

This list is short on purpose: a name here is a promise to keep. Add one only if most applications need it.
"""

from typing import TYPE_CHECKING

# The public modules, so that `oq.errors` works after `import orqestra as oq`.
from orqestra import (
    agents as agents,
)
from orqestra import (
    catalog as catalog,
)
from orqestra import (
    chains as chains,
)
from orqestra import (
    context as context,
)
from orqestra import (
    errors as errors,
)
from orqestra import (
    events as events,
)
from orqestra import (
    hooks as hooks,
)
from orqestra import (
    knowledge as knowledge,
)
from orqestra import (
    llm as llm,
)
from orqestra import (
    mcp as mcp,
)
from orqestra import (
    media as media,
)
from orqestra import (
    messages as messages,
)
from orqestra import (
    protocols as protocols,
)
from orqestra import (
    providers as providers,
)
from orqestra import (
    routing as routing,
)
from orqestra import (
    serialization as serialization,
)
from orqestra import (
    settings as settings,
)
from orqestra import (
    hosted as hosted,
)
from orqestra import (
    observability as observability,
)
from orqestra import (
    stores as stores,
)
from orqestra import (
    testing as testing,
)
from orqestra import (
    toolkit as toolkit,
)
from orqestra import (
    tools as tools,
)
from orqestra import (
    types as types,
)
from orqestra.agents import Agent, AgentResult, History, handoff
from orqestra.core.blocks import AudioPart, DocumentPart, ImagePart, ToolCall
from orqestra.core.context import Budget, RunContext
from orqestra.core.errors import (
    BudgetExceededError,
    OrqestraError,
    ProviderError,
    StructuredOutputError,
    ToolOutcomeUnknownError,
)
from orqestra.core.events import ReasoningDelta, TextDelta
from orqestra.core.hooks import HookManager
from orqestra.core.messages import assistant, system, user
from orqestra.core.protocols import ApprovalDecision, GuardrailResult, ToolContext
from orqestra.core.settings import Settings, load_settings
from orqestra.core.types import ChatResponse
from orqestra.core.usage import Usage
from orqestra.llm.client import LLM
from orqestra.llm.media import embed, image, speak, transcribe, video
from orqestra.llm.model import Model
from orqestra.llm.retry import Retry
from orqestra.llm.routing import Fallback, Routing
from orqestra.tools.decorator import tool
from orqestra.tools.executor import ToolExecution
from orqestra.tools.guards import AllowTools, ArgumentGuard, CallLimit, DenyTools, ReadOnly
from orqestra.tools.loop import ToolLoop, ToolLoopResult, arun_tools, run_tools

__version__ = "0.1.0"

__all__ = [
    "LLM",
    "Agent",
    "AgentResult",
    "AllowTools",
    "ApprovalDecision",
    "ArgumentGuard",
    "AudioPart",
    "Budget",
    "BudgetExceededError",
    "CallLimit",
    "ChatResponse",
    "DenyTools",
    "DocumentPart",
    "Fallback",
    "GuardrailResult",
    "History",
    "HookManager",
    "ImagePart",
    "Model",
    "OrqestraError",
    "ProviderError",
    "ReadOnly",
    "ReasoningDelta",
    "Retry",
    "Routing",
    "RunContext",
    "Settings",
    "StructuredOutputError",
    "TextDelta",
    "ToolCall",
    "ToolContext",
    "ToolExecution",
    "ToolLoop",
    "ToolLoopResult",
    "ToolOutcomeUnknownError",
    "Usage",
    "arun_tools",
    "assistant",
    "embed",
    "handoff",
    "image",
    "load_settings",
    "run_tools",
    "speak",
    "system",
    "tool",
    "transcribe",
    "user",
    "video",
]


if not TYPE_CHECKING:  # type checkers must keep reporting a misspelt name

    def __getattr__(name: str) -> object:
        """Names that moved into a module still work here, with a warning that says where they went."""
        from orqestra._moved import MOVED

        if name not in MOVED:
            raise AttributeError(f"module 'orqestra' has no attribute {name!r}")

        import warnings
        from importlib import import_module

        home = f"orqestra.{MOVED[name]}"
        warnings.warn(
            f"orqestra.{name} moved to {home}.{name}; the old place stops working in version 0.2.",
            DeprecationWarning,
            stacklevel=2,
        )

        return getattr(import_module(home), name)

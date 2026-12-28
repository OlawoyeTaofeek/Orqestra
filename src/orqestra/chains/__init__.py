"""Chains and prompt templates: join a template, a model, a parser, a search or your own function with ``>>``.

    import orqestra as oq
    from orqestra.chains import parse, template

    summarise = template(system="You summarise for busy managers.", user="Summarise:\\n{text}") >> llm >> parse()
    summarise.invoke({"text": report})                     # the summary, as text

    class Summary(BaseModel):
        title: str
        points: list[str]

    structured = template("Summarise:\\n{text}") >> llm >> parse(Summary)   # the model is asked for a Summary
    structured.invoke({"text": report}).points

Pieces:

* ``template(...)``: messages with ``{placeholders}`` (and ``placeholder("history")`` slots for message lists).
* a model (``LLM``), a knowledge base or retriever, an ``Agent``, or any function: each becomes a step with ``>>``;
  ``step(x, **options)`` makes one with options (``step(llm, temperature=0)``, ``step(kb, k=4)``).
* ``parse(...)``: text, JSON or a Pydantic model from the answer.
* ``parallel(a=..., b=...)``: several steps on the same input at once, giving a dict; ``passthrough()`` carries the
  input along.
* ``fn(function)``: your own function, sync or async.

Every chain has ``invoke`` / ``ainvoke``, ``batch`` / ``abatch`` and ``stream`` / ``astream``, runs inside the active
``RunContext`` (budget, events), and reports each step as a ``chain.step`` event.
"""

from orqestra.chains.steps import (
    Chain,
    ChainStream,
    Function,
    Model,
    Parallel,
    Parse,
    Passthrough,
    Runnable,
    Search,
    Step,
    SyncChainStream,
    fn,
    parallel,
    parse,
    passthrough,
    step,
)
from orqestra.chains.template import Placeholder, Template, placeholder, template

__all__ = [
    "Chain",
    "ChainStream",
    "Function",
    "Model",
    "Parallel",
    "Parse",
    "Passthrough",
    "Placeholder",
    "Runnable",
    "Search",
    "Step",
    "SyncChainStream",
    "Template",
    "fn",
    "parallel",
    "parse",
    "passthrough",
    "placeholder",
    "step",
    "template",
]

# src/orqestra/llm/client.py
"""``LLM``: the object applications talk to.

>>> llm = LLM("ollama:llama3.2")                 # or "groq:llama-3.3-70b-versatile", "openai:gpt-4o" ...
>>> llm.chat("Say hi in Yoruba").text            # synchronous (works in scripts and Jupyter)
>>> await llm.achat("Say hi")                    # asynchronous
>>> for event in llm.stream("Tell a story"): ... # or: async for event in llm.astream(...)

It resolves ``provider:model`` references (or ids from your ``llm.yml``), builds the
provider from settings, and wraps every call with what applications need: the
request is validated, checked against what the model can do *before* the network,
passed through hooks, counted against the run's budget, announced as events, and
structured output is parsed into your Pydantic class (``response.parsed``).

One model or many
-----------------
``LLM("openai:gpt-5")`` talks to that one model. ``LLM(models=[...])`` takes one model or a list; the
router then orders them per request (``routing=Routing(strategy="cost")``), and a model that fails for good
(``retry=`` spent) hands over to the next (``fallback=Fallback(order="cost")``)::

    llm = LLM(models=["openai:gpt-5", Model("deepseek:deepseek-chat", id="cheap")], routing=Routing(strategy="cost"))
    r = llm.chat("hi")
    r.model, r.routing.reason, r.attempts        # what served it, why it came first, every try

Naming a model (``LLM("x")``, ``chat(model="x")``, or ``llm.default`` in the settings) always uses exactly
that model: routing and fallback apply only when no model is named. Retries apply either way.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import random
import re
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence, Sized
from types import TracebackType
from typing import Any, Self

from orqestra.core.context import BudgetHold, RunContext, SystemClock, current_run_context
from orqestra.core.errors import (
    AgentTimeoutError,
    CapabilityMismatchError,
    ConfigurationError,
    OperationCancelledError,
    StructuredOutputError,
    error_from_exception,
)
from orqestra.core.events import (
    ErrorInfo,
    EventBus,
    LLMRequestCompleted,
    LLMRequestFailed,
    LLMRequestStarted,
    LLMRouted,
    LLMContent,
    LLMTextDelta,
    ReasoningDelta,
    StreamAccumulator,
    StreamEvent,
    StreamRaw,
    StreamStart,
    TextDelta,
    UsageEvent,
)
from orqestra.core.hooks import HookManager
from orqestra.core.ids import new_request_id
from orqestra.core.blocks import AudioPart, ImagePart, VideoPart
from orqestra.core.messages import SystemMessage, coerce_messages
from orqestra.core.protocols import Clock, Provider
from orqestra.core.settings import (
    FallbackSettings,
    ModelEntry,
    RetrySettings,
    RoutingSettings,
    Settings,
    get_settings,
)
from orqestra.core.typed_output import is_structured_type
from orqestra.core.types import Attempt, ChatRequest, ChatResponse, RoutingDecision
from orqestra.core.usage import Usage
from orqestra.llm.budgeting import areserve_call, requested_service_tier
from orqestra.llm.capabilities import ModelInfo, get_catalog
from orqestra.llm.model import as_entries
from orqestra.llm.price_sources import PriceLookup, shared_price
from orqestra.llm.pricing import service_tier_name, Price, apply_cost, price_from_entry
from orqestra.llm.registry import get_provider_factory
from orqestra.llm.retry import run_with_retry
from orqestra.llm.routing.fallback import FallbackState, root_error, should_fall_back
from orqestra.llm.routing.health import HealthTracker
from orqestra.llm.routing.router import Entry, RoutedPlan, Router
from orqestra.llm.routing.target import Target
from orqestra.llm.streaming import ChatStream, SyncChatStream, replay, run_sync
from orqestra.llm.structured import parse_structured

logger = logging.getLogger("orqestra.llm")

__all__ = ["LLM"]


class LLM:
    """A client for one model, or for several with routing and fallback.

    ``LLM`` is the object your application talks to. It turns a ``"provider:model"`` string into a working
    client and wraps every call with what production code needs:

    - the request is checked against what the model can do before anything is sent;
    - hooks run around the call, and every step is announced as an event;
    - the call's worst-case cost is reserved on the run's budget first;
    - a busy model is retried, and a model that fails for good hands over to the next one;
    - typed output is parsed into your Pydantic class (``response.parsed``);
    - the answer carries its tokens, its cost and where that price came from.

    The same code runs on every provider: change the string, and nothing else changes. A client is cheap to
    create, reusable and safe to share between concurrent calls. Every method has a sync and an async form
    (``chat`` / ``achat``, ``stream`` / ``astream``); the sync ones also work inside Jupyter.

    **One model or many.** ``LLM("openai:gpt-4o-mini")`` always uses that model. ``LLM(models=[...])`` lets the
    router pick the order for each request, and a model that fails for good hands over to the next. Naming a
    model (``LLM("x")`` or ``chat(..., model="x")``) turns routing and fallback off; retries apply either way.

    Args:
        model: Use exactly this model: ``"provider:model"``, or an id from your configuration.
        models: One model or a list (each a ``"provider:model"`` string or a ``Model(...)``). Without ``model``,
            the router picks the order per request. Replaces the ``llm.models`` of your settings.
        routing: ``Routing(strategy="priority" | "cost", max_cost_per_request=..., prefer=[...])``.
        fallback: ``Fallback(order=..., max_models=..., cooldown=...)``: what happens after a model fails for good.
        retry: ``Retry(max_attempts=...)`` on the same model before giving up on it.
        settings: Configuration (default: ``get_settings()``, which reads ``llm.yml`` / ``orqestra.yaml`` and the environment).
        providers: Ready-made provider instances by name, used instead of building them from settings
            (``{"fake": FakeProvider()}``; also how you pass a provider you configured yourself).
        hooks: ``HookManager`` run around every call.
        bus: Where events go (``llm.bus.subscribe(...)``).
        clock: Time source (``FakeClock`` in tests).
        rng: Random numbers for retry jitter. Replace it only in tests.

    Example:
        One model:

        ```python
        import orqestra as oq

        llm = oq.LLM("openai:gpt-4o-mini")
        answer = llm.chat("Say good morning in Yoruba.")

        print(answer.text)       # for example: E kaaro
        print(answer.cost_usd)   # what the call cost in dollars, or None when the price is unknown
        ```

        Several models, cheapest first, with retry and fallback:

        ```python
        llm = oq.LLM(
            models=["openai:gpt-4o-mini", "gemini:gemini-3.5-flash-lite"],
            routing=oq.Routing(strategy="cost"),
            retry=oq.Retry(max_attempts=3),
            fallback=oq.Fallback(cooldown=60),
        )
        answer = llm.chat("Hello!")
        print(answer.provider, answer.attempts)   # who answered, and every attempt on the way
        ```

        Close the client when you are done with it, or use it as a context manager:

        ```python
        with oq.LLM("ollama:llama3.2") as llm:
            print(llm.chat("Hi").text)
        ```

    See Also:
        ``Model`` to give a model an id and its own settings, ``Routing``, ``Retry`` and ``Fallback`` for the
        policies, and ``RunContext`` and ``Budget`` for spending limits.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        models: str | ModelEntry | Sequence[str | ModelEntry] | None = None,
        routing: RoutingSettings | None = None,
        fallback: FallbackSettings | None = None,
        settings: Settings | None = None,
        providers: Mapping[str, Provider] | None = None,
        hooks: HookManager | None = None,
        bus: EventBus | None = None,
        clock: Clock | None = None,
        retry: RetrySettings | None = None,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.model = model
        self._retry = retry
        self._rng = rng
        self._models = models
        self._routing = routing
        self._fallback = fallback
        self._settings = settings
        self._configured = models is None and routing is None and fallback is None
        self._explicit: dict[str, Provider] = {k.strip().lower(): v for k, v in (providers or {}).items()}
        self._built: dict[str, Provider] = {}
        self.hooks = hooks
        self.bus = bus if bus is not None else EventBus()
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.health = HealthTracker(self.clock)
        """Which models are failing right now (``llm.health.snapshots()``)."""

    @property
    def retry(self) -> RetrySettings:
        """The retry policy: the one passed to ``LLM(retry=...)``, else ``llm.retry`` from the settings."""
        return self._retry if self._retry is not None else self.settings.llm.retry

    # ============================================================ resolution
    @property
    def settings(self) -> Settings:
        """The settings in force, with ``models=``, ``routing=`` and ``fallback=`` applied on top."""
        if self._settings is None:
            self._settings = get_settings()

        if not self._configured:
            self._settings = self._apply_arguments(self._settings)
            self._configured = True

        return self._settings

    def _apply_arguments(self, base: Settings) -> Settings:
        llm = base.llm

        if self._models is not None:
            # New models: the base routing/fallback name the *old* ids, so start from the defaults.
            llm = llm.evolve(
                models=as_entries(self._models),
                default=None,
                routing=self._routing or RoutingSettings(),
                fallback=self._fallback or FallbackSettings(),
            )
        else:
            changes: dict[str, Any] = {}

            if self._routing is not None:
                changes["routing"] = self._routing

            if self._fallback is not None:
                changes["fallback"] = self._fallback

            llm = llm.evolve(**changes)

        return base.evolve(llm=llm)

    @property
    def routing(self) -> RoutingSettings:
        """The routing policy in force."""
        return self.settings.llm.routing

    @property
    def fallback(self) -> FallbackSettings:
        """The fallback policy in force."""
        return self.settings.llm.fallback

    def _resolve(self, model: str | None) -> Target:
        wanted = model or self.model
        ref = self.settings.resolve_model(wanted)
        entry = self.settings.llm.entry(wanted) if wanted else None
        name = ref.provider.strip().lower()
        provider = self._provider(name, entry.id if entry else None)
        self._require_chat_model(provider, name, ref.model)
        capabilities = entry.capabilities if entry is not None and entry.capabilities is not None else provider.capabilities(ref.model)

        found = self._catalog_price(provider, name, ref.model)
        lookup = found

        if entry is not None:
            mine = price_from_entry(entry, found.price)

            if mine is not found.price:  # the entry set its own rates
                lookup = PriceLookup(mine, "yours")

        return Target(
            provider, name, ref.model, self.settings.request_defaults(wanted), capabilities, lookup.price,
            id=entry.id if entry else None, price_source=lookup.source, price_checked_on=lookup.checked_on,
        )

    @staticmethod
    def _require_chat_model(provider: Provider, name: str, model: str) -> None:
        """Refuse an image, video or speech model before any request: ``chat`` cannot use it."""
        lookup = getattr(provider, "model_info", None)
        found = lookup(model) if callable(lookup) else None

        if found is None:
            catalog = get_catalog(name)
            found = catalog.get(model) if catalog is not None else None

        if isinstance(found, ModelInfo) and found.kind != "chat":
            raise CapabilityMismatchError(
                f"{name}/{model} is a {found.kind} model, not a chat model, so chat() cannot use it.",
                capability="chat",
                provider=name,
                model=model,
            )

    @staticmethod
    def _catalog_price(provider: Provider, name: str, model: str) -> PriceLookup:
        """The provider's price for ``model`` and where it came from (see ``orqestra.llm.price_sources``).

        Providers that are not ``BaseProvider`` fall back to the shared lists by provider name.
        """
        lookup = getattr(provider, "priced", None)

        if callable(lookup):
            found = lookup(model)

            if isinstance(found, PriceLookup):
                return found

        priced = getattr(provider, "price", None)

        if callable(priced):
            plain = priced(model)

            if isinstance(plain, Price):
                return PriceLookup(plain, "yours")

        return shared_price(name, model, get_catalog(name))

    def _provider(self, name: str, entry_id: str | None) -> Provider:
        if name in self._explicit:
            return self._explicit[name]

        key = entry_id or name

        if key in self._built:
            return self._built[key]

        settings = self.settings
        entry = settings.llm.entry(entry_id) if entry_id else None
        configured = settings.provider(name)
        kind = (entry.type if entry else None) or configured.type or name
        factory = get_provider_factory(kind)
        options: dict[str, Any] = {**configured.options, **(entry.options if entry else {})}
        headers: dict[str, str] = {**configured.headers, **(entry.headers if entry else {})}
        kwargs: dict[str, Any] = {
            "name": name,
            "api_key": settings.api_key(entry_id or name),
            "base_url": (entry.base_url if entry else None) or configured.base_url,
            "timeout": (entry.timeout if entry else None) or configured.timeout or settings.llm.timeout,
            "headers": headers or None,
            "options": options or None,
        }
        if configured.region and self._accepts(factory, "region"):
            kwargs["region"] = configured.region  # llm.yml `providers: qwen: {region: intl}`

        provider: Provider = factory(**{k: v for k, v in kwargs.items() if v is not None})
        self._built[key] = provider

        return provider

    @staticmethod
    def _accepts(factory: Any, parameter: str) -> bool:
        """Whether a provider factory takes ``parameter`` by name (so optional settings are passed only where they exist)."""
        try:
            return parameter in inspect.signature(factory).parameters
        except (TypeError, ValueError):
            return False

    def _context(self, context: RunContext | None) -> RunContext:
        return context or current_run_context() or self.new_context()

    def new_context(self, **options: Any) -> RunContext:
        """Start a new run on this client's event bus and clock.

        The run gets the ``budget:`` limits of your settings file, unless you pass ``budget=``. Pass the result as
        ``context=`` to group several calls into one run: they then share one budget, one deadline and one
        cancellation token.

        Args:
            **options: Passed to ``RunContext`` (``budget``, ``timeout``, ``attributes``, ``deps``...).

        Returns:
            A new ``RunContext``.

        Example:
            ```python
            run = llm.new_context(budget=oq.Budget(max_cost_usd=0.10))
            llm.chat("First question", context=run)
            llm.chat("Second question", context=run)
            print(run.budget.cost_usd)   # both calls together
            ```
        """
        options.setdefault("bus", self.bus)
        options.setdefault("clock", self.clock)

        if "budget" not in options and self.settings.budget.has_limits:
            options["budget"] = self.settings.budget.to_budget()

        return RunContext(**options)

    def _request(
        self,
        prompt: Any,
        target: Target,
        options: dict[str, Any],
        *,
        request_id: str | None = None,
        force_model: bool = False,
    ) -> tuple[ChatRequest, Any]:
        fmt = options.get("response_format")
        model_cls = fmt if is_structured_type(fmt) else None  # the Python type the answer is validated into

        if isinstance(prompt, ChatRequest):
            request = prompt.evolve(**options) if options else prompt

            if force_model or not request.model:
                request = request.evolve(model=target.model)
        else:
            system = options.pop("system", None)
            messages = coerce_messages(prompt)

            if system:
                messages = [SystemMessage(system), *messages]

            fields: dict[str, Any] = {**self._usable_defaults(target), **options}

            if request_id:
                fields["request_id"] = request_id

            request = ChatRequest(messages=messages, model=target.model, **fields)

        return request, model_cls

    def _usable_defaults(self, target: Target) -> dict[str, Any]:
        """The target's configured request defaults, minus a *shared* ``temperature`` / ``top_p`` the model rejects.

        A shared default (``llm: temperature: 0.2``) is meant for models that take one; when routing or fallback reaches a
        model that rejects sampling parameters (Claude 5.x, for example) it is left off instead of failing the request.
        A value set on that model itself, or passed to the call, is still sent, and the provider raises if it cannot be honoured.
        """
        caps = target.capabilities
        defaults = dict(target.defaults)

        if caps.temperature or not caps.verified:
            return defaults

        entry = self.settings.llm.entry(target.id) if target.id else None

        for key in ("temperature", "top_p"):
            if key in defaults and (entry is None or getattr(entry, key, None) is None):
                del defaults[key]

        return defaults

    # ================================================================ planning
    def _plan(self, prompt: Any, model: str | None, options: dict[str, Any]) -> tuple[RoutedPlan, Any]:
        """Decide which models this request may try, in order (and why), and build the request for each."""
        settings = self.settings
        wanted = model or self.model or settings.llm.default
        router = Router(self.routing, self.fallback, self.health)

        if wanted is not None or not settings.llm.models:
            target = self._resolve(model)
            request, chosen_cls = self._request(prompt, target, dict(options))

            return router.single(Entry(target.id or target.label, True, target, request)), chosen_cls

        request_id = prompt.request_id if isinstance(prompt, ChatRequest) else new_request_id()
        primary = {entry.id for entry in settings.llm.primary_models()}
        ordered = [*settings.llm.primary_models(), *settings.llm.fallback_only_models()]
        entries: list[Entry] = []
        model_cls: Any = None

        for configured in ordered:
            try:
                target = self._resolve(configured.id)
            except (ConfigurationError, CapabilityMismatchError) as exc:
                entries.append(Entry(configured.id, configured.id in primary, error=exc))
                continue

            request, found = self._request(prompt, target, dict(options), request_id=request_id, force_model=True)
            model_cls = model_cls if model_cls is not None else found
            entries.append(Entry(configured.id, configured.id in primary, target, request))

        return router.plan(entries), model_cls

    # ================================================================== chat
    async def achat(
        self,
        prompt: Any,
        *,
        model: str | None = None,
        context: RunContext | None = None,
        **options: Any,
    ) -> ChatResponse:
        """Send a prompt and wait for the complete answer.

        Use ``chat`` for the same call from synchronous code, and ``astream`` to show the answer while it is
        written.

        Args:
            prompt: A string, a list of messages (``[system("..."), user("...")]``), or a ``ChatRequest``.
            model: Use exactly this model for this call (no routing, no fallback).
            context: The run this call belongs to (budget, cancellation, events). Defaults to the active run, else a fresh one.
            **options: ``ChatRequest`` fields (``temperature``, ``max_tokens``, ``tools``, ``response_format``, ``reasoning`` ...),
                plus ``system="..."`` as a shortcut for a leading system message.

        Raises:
            ProviderError: The call failed (rate limit, auth, timeout ...) on the only model tried.
            FallbackExhaustedError: Several models were tried and every one failed (``.errors`` has each failure).
            RoutingError: No configured model could take the request (the message says why for each).
            UnsupportedFeatureError: The model cannot do what the request needs (checked before the network).
            StructuredOutputError: ``response_format`` was a schema and the answer did not fit.
            BudgetExceededError: The call could break a spending limit of the run; nothing was sent.

        Returns:
            The ``ChatResponse``: ``text``, ``parsed`` (with ``response_format``), ``tool_calls``, ``usage``,
            ``cost_usd``, ``provider``, ``model``, ``attempts`` and ``latency_ms``.

        Example:
            ```python
            import asyncio

            import orqestra as oq


            async def main() -> None:
                llm = oq.LLM("openai:gpt-4o-mini")
                answer = await llm.achat("Name three Nigerian dishes.", system="Answer in one line.", max_tokens=50)
                print(answer.text, answer.usage.total_tokens)


            asyncio.run(main())
            ```
        """
        ctx = self._context(context)
        plan, model_cls = self._plan(prompt, model, options)

        return await self._chat(ctx, plan, model_cls)

    def chat(self, prompt: Any, *, model: str | None = None, context: RunContext | None = None, **options: Any) -> ChatResponse:
        """Send a prompt and wait for the complete answer (the synchronous form of ``achat``).

        Works in scripts, web handlers and Jupyter notebooks. The arguments, return value and errors are those
        of ``achat``.

        Example:
            ```python
            from pydantic import BaseModel

            import orqestra as oq


            class Order(BaseModel):
                customer: str
                quantity: int
                item: str


            llm = oq.LLM("openai:gpt-4o-mini")
            reply = llm.chat("I'm Chidi. Abeg send me 2 bags of rice.", response_format=Order, temperature=0)
            print(reply.parsed)   # customer='Chidi' quantity=2 item='bags of rice'
            ```
        """
        return run_sync(self.achat(prompt, model=model, context=context, **options))

    async def _chat(self, ctx: RunContext, plan: RoutedPlan, model_cls: Any) -> ChatResponse:
        """Try the planned models in order: each gets its retries, then the next gets the request."""
        chain = plan.chain
        decision = plan.decision
        first_request = chain[0].request
        record: list[Attempt] = []
        state = FallbackState()
        began = ctx.clock.monotonic()

        if decision.strategy != "explicit":
            ctx.emit(LLMRouted(request_id=first_request.request_id if first_request else "", chosen=decision.chosen, decision=decision))

        for index, entry in enumerate(chain):
            target, planned = entry.target, entry.request

            if target is None or planned is None:  # pragma: no cover - the router only chains built entries
                raise RuntimeError(f"Model {entry.id!r} has no target.")

            request, early = await self._begin(ctx, target, planned)

            if early is not None:
                return await self._finish(ctx, target, request, early, model_cls, 0.0, record=False, routing=decision)

            request, hold = await areserve_call(ctx, target, request)

            try:
                try:
                    outcome = await run_with_retry(
                        lambda target=target, request=request: _guarded(ctx, target.provider.chat(request)),  # type: ignore[misc]
                        policy=self.retry,
                        ctx=ctx,
                        provider=target.provider_name,
                        model=target.model,
                        request_id=request.request_id,
                        rng=self._rng,
                        first_kind="fallback" if index else "primary",
                        start_number=len(record) + 1,
                        record=record,
                    )
                    response = outcome.value
                except Exception as exc:
                    error = error_from_exception(exc, provider=target.provider_name, model=target.model)
                    recovered = await self.hooks.llm_error(request, error, ctx) if self.hooks is not None else None

                    if recovered is None:
                        final = self._give_up(ctx, chain, index, state, request, error, began, attempts=len(record))

                        if final is None:
                            continue

                        if final is exc:
                            raise

                        raise final from (exc if final is error else error)

                    response = recovered
                else:
                    self.health.record_success(entry.id)

                if len(record) > 1 or not response.attempts:
                    response = response.evolve(attempts=list(record))

                return await self._finish(ctx, target, request, response, model_cls, began, routing=decision, hold=hold)
            finally:
                if hold is not None:
                    await hold.arelease()  # does nothing once settled with the real usage

        raise RuntimeError("The model chain was empty.")  # pragma: no cover - the router never returns an empty chain

    def _give_up(
        self,
        ctx: RunContext,
        chain: Sequence[Entry],
        index: int,
        state: FallbackState,
        request: ChatRequest,
        error: Exception,
        began: float,
        *,
        attempts: int,
    ) -> Exception | None:
        """Model ``index`` of the chain has failed for good: ``None`` to go on with the next, or the error to raise."""
        entry = chain[index]
        target = entry.target

        if target is None:  # pragma: no cover - the router only chains built entries
            raise RuntimeError(f"Model {entry.id!r} has no target.")

        state.failed(target.label, error)
        moves_on = should_fall_back(self.fallback, error)

        if moves_on:
            self.health.record_failure(entry.id, root_error(error), cooldown=self.fallback.cooldown)

            if index + 1 < len(chain):
                following = chain[index + 1].target

                if following is not None:
                    ctx.emit(state.event(request.request_id, following.label))

                return None

        self._failed(ctx, target, request, error, began, attempts=attempts)

        return state.exhausted() if moves_on and state.tried > 1 else error

    async def _begin(self, ctx: RunContext, target: Target, request: ChatRequest) -> tuple[ChatRequest, ChatResponse | None]:
        """Validate, capability-check, run ``llm.before`` hooks and announce the call."""
        request.check()
        target.capabilities.check(request, provider=target.provider_name, model=target.model)
        await ctx.acheck()

        if self.hooks is not None:
            outcome = await self.hooks.llm_before(request, ctx)
            request = outcome.request

            if outcome.response is not None:
                return request, outcome.response

        ctx.emit(
            LLMRequestStarted(
                request_id=request.request_id,
                provider=target.provider_name,
                model=target.model,
                message_count=len(request.messages),
                tool_count=len(request.tools),
                streaming=request.stream,
            )
        )

        return request, None

    async def _finish(
        self,
        ctx: RunContext,
        target: Target,
        request: ChatRequest,
        response: ChatResponse,
        model_cls: Any,
        started: float,
        *,
        record: bool = True,
        routing: RoutingDecision | None = None,
        hold: BudgetHold | None = None,
    ) -> ChatResponse:
        latency = max(0.0, (ctx.clock.monotonic() - started) * 1000.0) if record else 0.0

        if record:
            attempts = response.attempts or [
                Attempt.success(
                    number=1,
                    provider=response.provider,
                    model=response.model,
                    duration_ms=latency,
                    request_id=request.request_id,
                )
            ]
            response = response.evolve(attempts=attempts, latency_ms=latency, request_id=request.request_id)
            response = response.evolve(usage=_priced_usage(response, request, target))
            await ctx.arecord_usage(response.usage, hold=hold)

        if routing is not None:
            response = response.evolve(routing=routing)

        if request.response_format.type == "text" and (problem := _no_answer(request, response)):
            logger.warning(problem)

        try:
            response = self._parse(request, response, model_cls)
        except StructuredOutputError as exc:
            exc.response = response  # already paid for: a caller that asks again can keep it in the record

            raise

        if self.hooks is not None:
            response = await self.hooks.llm_after(request, response, ctx)

        if ctx.bus.asks_for("llm.content"):  # a trace store keeps full content: give it the call as sent and answered
            ctx.emit(_content(request, response))

        ctx.emit(LLMRequestCompleted.from_response(response))

        return response

    @staticmethod
    def _parse(request: ChatRequest, response: ChatResponse, model_cls: Any) -> ChatResponse:
        fmt = request.response_format

        if fmt.type == "text" or response.has_tool_calls or response.parsed is not None:
            return response

        if problem := _no_answer(request, response):
            raise StructuredOutputError(problem, text=response.text)

        if fmt.type == "regex":
            return LLM._check_regex(fmt.pattern or "", response)

        parsed = parse_structured(
            response.text,
            schema=fmt.json_schema,
            model=model_cls,
            truncated=response.finish_reason == "length",
        )

        return response.evolve(parsed=parsed)

    @staticmethod
    def _check_regex(pattern: str, response: ChatResponse) -> ChatResponse:
        """The whole answer must match the pattern; the matched text becomes ``response.parsed``."""
        text = response.text
        found = re.fullmatch(pattern, text) or re.fullmatch(pattern, text.strip())

        if found is None:
            raise StructuredOutputError(
                f"The model's answer does not match the pattern {pattern!r}: {text[:200]!r}"
                + (" (the answer was cut off by max_tokens)" if response.finish_reason == "length" else ""),
                text=text,
            )

        return response.evolve(parsed=found.group(0))

    @staticmethod
    def _failed(
        ctx: RunContext, target: Target, request: ChatRequest, error: BaseException, started: float, *, attempts: int = 1
    ) -> None:
        ctx.emit(
            LLMRequestFailed(
                request_id=request.request_id,
                provider=target.provider_name,
                model=target.model,
                attempts=max(attempts, 1),
                error=ErrorInfo.from_exception(error),
                latency_ms=max(0.0, (ctx.clock.monotonic() - started) * 1000.0),
            )
        )

    # =============================================================== streaming
    def astream(
        self, prompt: Any, *, model: str | None = None, context: RunContext | None = None, **options: Any
    ) -> ChatStream:
        """Stream the answer while it is written.

        Iterate the stream for every event (``TextDelta``, ``ReasoningDelta``, tool-call pieces, usage), or
        ``stream.text()`` for the text alone. After the loop, ``stream.response`` is the complete
        ``ChatResponse``, with its usage and cost.

        Until the model's first content arrives (text, reasoning or a tool call), a failure is handled as in
        ``achat``: it is retried, then the next model is tried, and you notice only the wait. After that a failure
        is always raised, because a second try would repeat what you already have.

        Args:
            prompt: A string, a list of messages, or a ``ChatRequest``.
            model: Use exactly this model (no routing, no fallback).
            context: The run this call belongs to. Defaults to the active run, else a fresh one.
            **options: The options of ``achat``.

        Returns:
            A ``ChatStream`` to use with ``async for``. The request is sent when the loop starts.

        Raises:
            StreamInterruptedError: The connection failed after the first content; ``partial_text`` holds what
                arrived. Also every error of ``achat``.

        Example:
            ```python
            stream = llm.astream("Tell me a short story about a market.")
            async for piece in stream.text():
                print(piece, end="", flush=True)
            print(stream.response.cost_usd)
            ```
        """
        ctx = self._context(context)
        plan, model_cls = self._plan(prompt, model, {**options, "stream": True})
        stream = ChatStream()
        stream._attach(self._stream_events(ctx, plan, model_cls, stream))

        return stream

    def stream(
        self, prompt: Any, *, model: str | None = None, context: RunContext | None = None, **options: Any
    ) -> SyncChatStream:
        """Stream the answer while it is written (the synchronous form of ``astream``).

        Example:
            ```python
            import orqestra as oq

            stream = oq.LLM("openai:gpt-4o-mini").stream("Tell me a short story about a market.")
            for piece in stream.text():
                print(piece, end="", flush=True)

            print()
            print("cost:", stream.response.cost_usd)   # the full response, once the stream is read
            ```
        """
        return SyncChatStream(self.astream(prompt, model=model, context=context, **options))

    async def _stream_events(
        self, ctx: RunContext, plan: RoutedPlan, model_cls: Any, holder: ChatStream
    ) -> AsyncGenerator[StreamEvent, None]:
        """Open a stream on the first planned model that delivers content, then pass its events on."""
        chain = plan.chain
        decision = plan.decision
        first_request = chain[0].request
        record: list[Attempt] = []
        state = FallbackState()
        began = ctx.clock.monotonic()

        if decision.strategy != "explicit":
            ctx.emit(LLMRouted(request_id=first_request.request_id if first_request else "", chosen=decision.chosen, decision=decision))

        for index, entry in enumerate(chain):
            target, planned = entry.target, entry.request

            if target is None or planned is None:  # pragma: no cover - the router only chains built entries
                raise RuntimeError(f"Model {entry.id!r} has no target.")

            request, early = await self._begin(ctx, target, planned)

            if early is not None:
                for event in replay(early):
                    yield event

                holder._response = await self._finish(ctx, target, request, early, model_cls, 0.0, record=False, routing=decision)

                return

            request, hold = await areserve_call(ctx, target, request)

            try:
                try:
                    outcome = await run_with_retry(
                        lambda target=target, request=request: _guarded(ctx, _open_stream(target.provider, request)),  # type: ignore[misc]
                        policy=self.retry,
                        ctx=ctx,
                        provider=target.provider_name,
                        model=target.model,
                        request_id=request.request_id,
                        rng=self._rng,
                        first_kind="fallback" if index else "primary",
                        start_number=len(record) + 1,
                        record=record,
                    )
                except Exception as exc:
                    error = error_from_exception(exc, provider=target.provider_name, model=target.model)
                    final = self._give_up(ctx, chain, index, state, request, error, began, attempts=len(record))

                    if final is None:
                        continue

                    if final is exc:
                        raise

                    raise final from (exc if final is error else error)

                opening, rest = outcome.value
                opened = ctx.clock.monotonic()
                accumulator = StreamAccumulator()
                live = ctx.bus.asks_for("llm.text.delta")  # a live view is watching: pass the text on as it comes

                try:
                    for event in opening:
                        accumulator.add(event)

                        if live:
                            _show_live(ctx, request.request_id, event)

                        yield event

                    async for event in rest:
                        # this call's budget is already held: per chunk only cancellation and the deadline matter
                        ctx.cancel.raise_if_cancelled()

                        if ctx.expired:
                            ctx.check()
                        accumulator.add(event)

                        if live:
                            _show_live(ctx, request.request_id, event)

                        yield event
                except Exception as exc:
                    error = error_from_exception(exc, provider=target.provider_name, model=target.model)
                    self._failed(ctx, target, request, error, began, attempts=len(record))

                    if should_fall_back(self.fallback, error):
                        self.health.record_failure(entry.id, root_error(error), cooldown=self.fallback.cooldown)

                    if error is exc:
                        raise

                    raise error from exc
                finally:
                    await _close_stream(rest)

                self.health.record_success(entry.id)
                now = ctx.clock.monotonic()
                streamed_ms = max(0.0, (now - opened) * 1000.0)  # the attempt so far only counts the wait for the first content
                record[-1] = record[-1].evolve(duration_ms=(record[-1].duration_ms or 0.0) + streamed_ms)
                response = accumulator.to_response(
                    model=target.model,
                    provider=target.provider.name,
                    request_id=request.request_id,
                    latency_ms=max(0.0, (now - began) * 1000.0),
                ).evolve(attempts=list(record))
                holder._response = await self._finish(ctx, target, request, response, model_cls, began, routing=decision, hold=hold)

                return
            finally:
                if hold is not None:
                    await hold.arelease()  # does nothing once settled with the real usage

    # ============================================================ live prices
    async def arefresh_prices(self) -> dict[str, int | Exception]:
        """Load the live model list of every provider this client uses and keep it, so costs come from the provider's own prices.

        Providers that publish prices (OpenRouter, Together, Hugging Face) answer; the others have nothing to fetch and are
        skipped. A failure for one provider (no network, a bad key) is returned in the result and never raised: that provider
        keeps using the shipped ``models.json``. Your own prices (``input_cost_per_mtok`` in ``llm.yml``) always win.

        Returns:
            ``{provider name: number of models loaded}``, or the exception for a provider that failed.
        """
        done: dict[str, int | Exception] = {}
        seen: set[int] = set()
        wanted: list[tuple[str, str | None]] = [(e.ref.provider.strip().lower(), e.id) for e in self.settings.llm.models if e.enabled]

        if self.model:  # LLM("provider:model") has no entry, only the model string
            try:
                wanted.append((self.settings.resolve_model(self.model).provider.strip().lower(), None))
            except Exception:  # noqa: BLE001 - an unresolvable default is reported by the call that uses it
                pass

        wanted.extend((name, None) for name in self._explicit)

        for name, entry_id in wanted:
            try:
                provider = self._provider(name, entry_id)
            except Exception as error:  # noqa: BLE001 - a provider that cannot be built is reported, not raised
                done.setdefault(name, error)
                continue

            # Only some providers publish prices; the others have no such method.
            refresh: Callable[[], Awaitable[Sized]] | None = getattr(provider, "refresh_prices", None)

            if not callable(refresh) or id(provider) in seen:
                continue

            seen.add(id(provider))

            try:
                done[name] = len(await refresh())
            except Exception as error:  # noqa: BLE001
                done[name] = error

        return done

    def refresh_prices(self) -> dict[str, int | Exception]:
        """Fetch the providers' live prices (the synchronous form of ``arefresh_prices``).

        Example:
            ```python
            llm = oq.LLM("openrouter:openai/gpt-4o-mini")
            print(llm.refresh_prices())   # {'openrouter': <models loaded>}, or the error for a provider that failed
            ```
        """
        return run_sync(self.arefresh_prices())

    # ================================================================ cleanup
    async def aclose(self) -> None:
        """Close the network connections of the providers this client created.

        Providers you passed in with ``providers=`` are left open: they belong to you. A closed client can still
        be used; it opens new connections when needed.
        """
        for provider in self._built.values():
            await provider.aclose()

        self._built.clear()

    def close(self) -> None:
        """Close the network connections (the synchronous form of ``aclose``)."""
        run_sync(self.aclose())

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        if self.model is None and self._models is not None:
            count = 1 if isinstance(self._models, (str, ModelEntry)) else len(self._models)

            return f"LLM(models={count})"

        return f"LLM(model={self.model!r})"


# ============================================================================
# HELPERS
# ============================================================================


def _priced_usage(response: ChatResponse, request: ChatRequest, target: Target) -> Usage:
    """The response's usage with its cost, where that cost came from, and a note when it is unknown or a bound.

    A cost the provider reported itself (OpenRouter, xAI) is the most exact and is kept as it is. Otherwise the cost
    is computed from the target's price, on the service tier that actually served the call: the one the provider
    reported, else the one requested.
    """
    usage = response.usage

    if usage.cost_usd is not None:  # reported by the provider: what it will bill
        return usage if usage.price_source is not None else usage.evolve(price_source="provider")

    reported = usage.provider_data.get("service_tier") or response.provider_data.get("service_tier")
    requested = requested_service_tier(request)

    if reported is not None and service_tier_name(requested) not in (None, service_tier_name(reported)):
        # e.g. OpenAI serves "fast" and reports "priority": which rate applies is not known, so no cost is guessed
        return usage.evolve(
            price_note=f"the call asked for the '{requested}' service tier and the provider reported '{reported}'; "
            "which price applies is not known"
        )

    tier = reported if reported is not None else requested
    priced = apply_cost(
        usage,
        target.price,
        service_tier=tier,
        media=_media_kinds(request, response),
        long_cache=_long_cache(request),
        explicit_cache=any(getattr(part, "cache_control", None) is not None for m in request.messages for part in m.parts),
    )

    if priced.cost_usd is None:
        return priced

    return priced.evolve(price_source=target.price_source, price_checked_on=target.price_checked_on)


def _long_cache(request: ChatRequest) -> bool:
    """True when the request asked for a prompt-cache lifetime longer than the default (a ``ttl`` on a cache hint
    other than five minutes, or OpenAI's ``prompt_cache_retention`` other than in-memory)."""
    for options in request.provider_options.values():
        if isinstance(options, Mapping) and options.get("prompt_cache_retention") not in (None, "in_memory", "in-memory"):
            return True

    for message in request.messages:
        for part in message.parts:
            hint = getattr(part, "cache_control", None)

            if hint is not None and hint.ttl not in (None, "5m"):
                return True

    return False


def _media_kinds(request: ChatRequest, response: ChatResponse) -> set[str]:
    """Kinds of content some models charge per item: sent images, audio, video; returned images."""
    kinds: set[str] = set()
    names = {ImagePart: "image", AudioPart: "audio", VideoPart: "video"}

    for message in request.messages:
        for part in message.parts:
            for cls, name in names.items():
                if isinstance(part, cls):
                    kinds.add(name)

    if any(isinstance(part, ImagePart) for part in response.message.parts):
        kinds.add("output_image")

    return kinds


def _show_live(ctx: RunContext, request_id: str, event: Any) -> None:
    """Pass streamed text to live views (``LLMTextDelta``); other stream events are not repeated on the bus."""
    if isinstance(event, TextDelta) and event.text:
        ctx.emit(LLMTextDelta(request_id=request_id, text=event.text))
    elif isinstance(event, ReasoningDelta) and event.text:
        ctx.emit(LLMTextDelta(request_id=request_id, text=event.text, reasoning=True))


async def _open_stream(
    provider: Provider, request: ChatRequest
) -> tuple[list[StreamEvent], AsyncIterator[StreamEvent]]:
    """Start a stream and read up to its first content: ``(events so far, the rest)``.

    Nothing is shown to the caller until this returns, so a failure in here can be retried without repeating anything.
    """
    events = aiter(provider.stream(request))
    opening: list[StreamEvent] = []

    try:
        async for event in events:
            opening.append(event)

            if not isinstance(event, (StreamStart, UsageEvent, StreamRaw)):
                break
    except BaseException:
        await _close_stream(events)

        raise

    return opening, events


async def _close_stream(events: AsyncIterator[StreamEvent]) -> None:
    """Release the connection behind a stream that will not be read further (a no-op once it has ended)."""
    close = getattr(events, "aclose", None)

    if close is not None:
        await close()


def _no_answer(request: ChatRequest, response: ChatResponse) -> str | None:
    """Why the reply is empty when the token limit ended it before the answer began, else ``None``.

    Models that think first spend ``max_tokens`` on thinking too, so a small limit leaves nothing for the answer.
    """
    if response.finish_reason != "length" or response.text.strip() or response.has_tool_calls:
        return None

    name = f"{response.provider}:{response.model}"
    thinking, written = response.usage.reasoning_tokens or 0, response.usage.output_tokens or 0
    limit = f"max_tokens (now {request.max_tokens})" if request.max_tokens else "max_tokens"

    if thinking:
        return (
            f"{name} returned no answer: it spent {thinking} of {max(written, thinking)} output tokens on thinking and then "
            f"reached the limit. Raise {limit}; models that think first often need 1,000 or more."
        )

    return f"{name} returned no answer: it reached the token limit before writing any text. Raise {limit}."


async def _guarded(ctx: RunContext, awaitable: Any) -> Any:
    """Await ``awaitable`` but stop early if the run is cancelled or its deadline passes."""
    task = asyncio.ensure_future(awaitable)
    waiter = asyncio.ensure_future(ctx.cancel.wait())

    try:
        done, _ = await asyncio.wait({task, waiter}, timeout=ctx.remaining_seconds(), return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        if not waiter.done():
            waiter.cancel()

    if task in done:
        return task.result()

    task.cancel()

    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task

    ctx.check()  # raises OperationCancelledError or AgentTimeoutError

    raise OperationCancelledError("The model call was stopped.") if ctx.cancel.cancelled else AgentTimeoutError(timeout=ctx.timeout)


_ = StructuredOutputError  # re-exported for convenience in documentation


def _content(request: ChatRequest, response: ChatResponse) -> LLMContent:
    """The call's messages, settings and answer as plain JSON (for ``llm.content``)."""
    from orqestra.core.messages import message_to_dict

    settings = {
        key: value
        for key, value in {"temperature": request.temperature, "top_p": request.top_p, "max_tokens": request.max_tokens,
                           "seed": request.seed, "stream": request.stream, "response_format": request.response_format.type}.items()
        if value is not None
    }
    calls = [{"id": call.id, "name": call.name, "arguments": call.arguments} for call in response.message.tool_calls]

    return LLMContent(
        request_id=request.request_id,
        messages=[message_to_dict(message) for message in request.messages],
        tools=[tool.name for tool in request.tools],
        settings=settings,
        output=response.message.text or None,
        tool_calls=calls,
    )


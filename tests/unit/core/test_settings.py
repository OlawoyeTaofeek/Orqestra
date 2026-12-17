"""Tests for orqestra.core.settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from orqestra.core.context import Budget
from orqestra.core.errors import (
    AuthenticationError,
    ConfigFileError,
    ConfigurationError,
    ContextWindowExceededError,
    EnvironmentVariableMissingError,
    InvalidModelReferenceError,
    InvalidResponseError,
    MissingCredentialsError,
    ProviderConnectionError,
    ProviderServerError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
    SecretInConfigError,
    StreamTimeoutError,
    ToolExecutionError,
)
from orqestra.core.settings import (
    FallbackSettings,
    ModelEntry,
    ModelRef,
    RetrySettings,
    Settings,
    configure,
    deep_merge,
    error_kinds,
    expand_env,
    get_settings,
    infer_provider,
    load_settings,
    parse_model_ref,
    reset_settings,
)

FULL = """\
llm:
  temperature: 0.2
  max_tokens: 1000
  timeout: 30
  models:
    - id: cheap
      model: deepseek:deepseek-chat
      api_key: ${DEEPSEEK_API_KEY}
    - id: balanced
      model: openai:gpt-4o-mini
      api_key: ${OPENAI_API_KEY}
    - id: strong
      model: openai:gpt-4o
      api_key: ${OPENAI_API_KEY}
      temperature: 0.1
    - id: backup
      model: anthropic:claude-sonnet-4-5
      api_key: ${ANTHROPIC_API_KEY}
  routing:
    strategy: cost
    filter:
      capabilities: auto
    max_cost_per_request: 0.05
    prefer: [cheap, balanced]
  retry:
    max_attempts: 4
    backoff: exponential
    initial_delay: 1
    max_delay: 20
    jitter: true
    respect_retry_after: true
    retry_on: [rate_limit, timeout, server_error, connection_error]
  fallback:
    enabled: true
    order: cost
    on: [rate_limit, timeout, server_error, connection_error, auth_error, context_length]
    max_models: 4
    cooldown: 60
  on_all_failed: raise
providers:
  ollama:
    base_url: http://localhost:11434
budget:
  max_cost_usd: 1.5
"""


def write(tmp_path: Path, text: str, name: str = "orqestra.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text)

    return path


def load(tmp_path: Path, text: str | None = None, **kwargs: object) -> Settings:
    if text is not None:
        write(tmp_path, text)

    kwargs.setdefault("environ", {})
    kwargs.setdefault("home", tmp_path / "nohome")
    kwargs.setdefault("cwd", tmp_path)

    return load_settings(**kwargs)  # type: ignore[arg-type]


class TestExpandEnv:
    def test_forms(self) -> None:
        env = {"A": "1", "EMPTY": ""}
        assert expand_env("${A}-${env:A}", env) == "1-1"
        assert expand_env("${MISSING:-dflt}", env) == "dflt"
        assert expand_env("${EMPTY:-x}", env) == "x"
        assert expand_env("price $${A}", env) == "price ${A}"

    def test_missing_strict_and_lenient(self) -> None:
        with pytest.raises(EnvironmentVariableMissingError) as info:
            expand_env("${NOPE}", {})
        assert info.value.env_var == "NOPE"
        assert expand_env("x ${NOPE}", {}, strict=False) == "x ${NOPE}"


class TestModelRefs:
    @pytest.mark.parametrize(
        ("text", "provider", "model"),
        [
            ("openai:gpt-5", "openai", "gpt-5"),
            ("OpenAI:gpt-5", "openai", "gpt-5"),
            ("ollama:llama3.2:3b", "ollama", "llama3.2:3b"),
            ("claude-sonnet-5-5", "anthropic", "claude-sonnet-5-5"),
            ("gpt-5", "openai", "gpt-5"),
            ("o3-mini", "openai", "o3-mini"),
        ],
    )
    def test_parse(self, text: str, provider: str, model: str) -> None:
        ref = parse_model_ref(text)
        assert (ref.provider, ref.model) == (provider, model) and str(ref) == f"{provider}:{model}"

    def test_default_provider_for_unknown_bare_name(self) -> None:
        assert parse_model_ref("my-model", default_provider="vllm") == ModelRef(provider="vllm", model="my-model")

    def test_unknown_bare_name_raises(self) -> None:
        with pytest.raises(InvalidModelReferenceError, match="provider:model"):
            parse_model_ref("my-model")
        with pytest.raises(InvalidModelReferenceError):
            parse_model_ref("  ")

    def test_infer(self) -> None:
        assert infer_provider("gemini-2.5-pro") == "gemini" and infer_provider("zzz") is None


class TestLoading:
    def test_defaults_without_files(self, tmp_path: Path) -> None:
        settings = load(tmp_path)
        assert settings.llm.default is None and settings.llm.retry.max_attempts == 3 and settings.llm.models == ()
        assert settings.source_files == () and not settings.budget.has_limits

    def test_full_file(self, tmp_path: Path) -> None:
        settings = load(tmp_path, FULL)
        assert settings.source_files == (str(tmp_path / "orqestra.yaml"),)
        llm = settings.llm
        assert [m.id for m in llm.models] == ["cheap", "balanced", "strong", "backup"]
        assert llm.retry.max_attempts == 4 and llm.retry.jitter == 0.2 and llm.timeout == 30
        assert llm.routing.strategy == "cost" and llm.routing.max_cost_per_request == 0.05
        assert llm.routing.prefer == ("cheap", "balanced") and llm.routing.filter.capabilities == "auto"
        assert llm.fallback.order == "cost" and llm.fallback.max_models == 4 and llm.fallback.cooldown == 60
        assert llm.fallback.on == ("rate_limit", "timeout", "server_error", "connection_error", "auth_error", "context_length")
        assert llm.on_all_failed == "raise" and settings.budget.max_cost_usd == 1.5

    def test_on_key_is_not_turned_into_a_boolean(self, tmp_path: Path) -> None:
        # plain YAML 1.1 would read `on:` as True
        assert load(tmp_path, "llm:\n  fallback:\n    on: [timeout]\n").llm.fallback.on == ("timeout",)

    def test_empty_file_is_fine(self, tmp_path: Path) -> None:
        assert load(tmp_path, "").llm.default is None

    def test_project_file_found_in_parent_directory(self, tmp_path: Path) -> None:
        write(tmp_path, "llm: {default: openai:gpt-5}\n")
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        assert load(tmp_path, None, cwd=sub).llm.default == "openai:gpt-5"

    def test_llm_yml_is_discovered_and_layered_over_orqestra_yaml(self, tmp_path: Path) -> None:
        write(tmp_path, "llm: {timeout: 10, max_tokens: 50}\nbudget: {max_cost_usd: 3}\n")
        write(tmp_path, "llm: {max_tokens: 99}\n", "llm.yml")
        settings = load(tmp_path)
        assert settings.llm.timeout == 10 and settings.llm.max_tokens == 99 and settings.budget.max_cost_usd == 3
        assert len(settings.source_files) == 2

    def test_user_file_then_project_file_override(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        (home / "config.yaml").write_text("llm:\n  timeout: 10\n  retry: {max_attempts: 9, initial_delay: 1}\n")
        write(tmp_path, "llm:\n  retry: {max_attempts: 2}\n")
        settings = load(tmp_path, None, home=home)
        assert settings.llm.timeout == 10 and settings.llm.retry.max_attempts == 2 and settings.llm.retry.initial_delay == 1
        assert len(settings.source_files) == 2

    def test_explicit_path(self, tmp_path: Path) -> None:
        path = write(tmp_path, "llm: {timeout: 5}\n", "custom.yaml")
        assert load_settings(path, environ={}, search=False).llm.timeout == 5

    def test_missing_explicit_path(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="does not exist"):
            load_settings(tmp_path / "nope.yaml", environ={})

    def test_orqestra_config_env_var(self, tmp_path: Path) -> None:
        path = write(tmp_path, "llm: {timeout: 7}\n", "elsewhere.yaml")
        assert load(tmp_path, None, environ={"ORQESTRA_CONFIG": str(path)}).llm.timeout == 7
        with pytest.raises(ConfigFileError):
            load(tmp_path, None, environ={"ORQESTRA_CONFIG": str(tmp_path / "gone.yaml")})

    def test_env_overrides_file(self, tmp_path: Path) -> None:
        env = {
            "ORQESTRA_LLM__RETRY__MAX_ATTEMPTS": "7",
            "ORQESTRA_BUDGET__MAX_COST_USD": "2.5",
            "ORQESTRA_LLM__DEFAULT": "strong",
            "ORQESTRA_TELEMETRY__CAPTURE_CONTENT": "true",
            "ORQESTRA_LLM__ON_ALL_FAILED": "return_error",
            "ORQESTRA_HOME": "/ignored",
            "UNRELATED": "x",
        }
        settings = load(tmp_path, FULL, environ=env)
        assert settings.llm.retry.max_attempts == 7 and settings.budget.max_cost_usd == 2.5
        assert settings.llm.default == "strong" and settings.telemetry.capture_content is True
        assert settings.llm.on_all_failed == "return_error"

    def test_overrides_beat_env(self, tmp_path: Path) -> None:
        settings = load(
            tmp_path, FULL, environ={"ORQESTRA_LLM__TIMEOUT": "5"}, overrides={"llm": {"timeout": 99, "retry": {"jitter": 0}}}
        )
        assert settings.llm.timeout == 99 and settings.llm.retry.jitter == 0 and settings.llm.retry.max_attempts == 4

    def test_env_reference_expanded_in_plain_fields(self, tmp_path: Path) -> None:
        text = "providers:\n  ollama:\n    base_url: ${HOST:-http://localhost}:11434\n"
        assert load(tmp_path, text).provider("ollama").base_url == "http://localhost:11434"
        assert load(tmp_path, text, environ={"HOST": "http://box"}).provider("ollama").base_url == "http://box:11434"

    def test_missing_env_reference_in_plain_field(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="NOPE"):
            load(tmp_path, "providers:\n  x:\n    base_url: ${NOPE}\n")


class TestSecrets:
    def test_plaintext_key_refused_with_file_and_line(self, tmp_path: Path) -> None:
        text = "llm:\n  models:\n    - id: a\n      model: openai:gpt-5\n      api_key: hunter2\n"
        with pytest.raises(SecretInConfigError) as info:
            load(tmp_path, text)
        assert info.value.field == "llm.models[0].api_key" and info.value.line == 5
        assert info.value.path.endswith("orqestra.yaml") and "hunter2" not in str(info.value)

    def test_key_shaped_value_refused_under_any_name(self, tmp_path: Path) -> None:
        with pytest.raises(SecretInConfigError):
            load(tmp_path, "providers:\n  x:\n    options: {note: sk-abcdefghijklmnop1234}\n")

    def test_secret_in_header_refused_but_reference_allowed(self, tmp_path: Path) -> None:
        with pytest.raises(SecretInConfigError, match="Authorization"):
            load(tmp_path, "telemetry:\n  otlp_headers:\n    Authorization: Bearer abc\n")
        ok = load(tmp_path, "telemetry:\n  otlp_headers:\n    Authorization: Bearer ${TOKEN}\n")
        assert ok.telemetry.otlp_headers["Authorization"] == "Bearer ${TOKEN}"  # still a reference
        assert ok.expand("Bearer ${TOKEN}", environ={"TOKEN": "t"}) == "Bearer t"

    def test_token_budget_fields_are_not_secrets(self, tmp_path: Path) -> None:
        assert load(tmp_path, "budget: {max_total_tokens: 100}\n").budget.max_total_tokens == 100

    def test_secrets_allowed_from_overrides(self, tmp_path: Path) -> None:
        settings = load(tmp_path, overrides={"providers": {"openai": {"api_key": "sk-literal-from-code-123"}}})
        assert settings.api_key("openai", environ={}) == "sk-literal-from-code-123"

    def test_reference_stays_lazy_and_hidden(self, tmp_path: Path) -> None:
        settings = load(tmp_path, FULL)  # all keys unset: loading still works
        assert "OPENAI_API_KEY" not in repr(settings.llm.entry("strong"))
        dumped = settings.to_dict(mode="json")["llm"]["models"][2]["api_key"]
        assert dumped != "${OPENAI_API_KEY}"
        assert settings.api_key("strong", environ={"OPENAI_API_KEY": "sk-1"}) == "sk-1"
        with pytest.raises(EnvironmentVariableMissingError):
            settings.api_key("cheap", environ={})


class TestApiKey:
    def test_model_key_beats_provider_key_beats_conventional_variable(self) -> None:
        settings = Settings(
            llm={"models": [{"id": "a", "model": "openai:gpt-5", "api_key": "${A}"}, {"id": "b", "model": "openai:gpt-5"}]},  # type: ignore[arg-type]
            providers={"openai": {"api_key": "${P}"}},  # type: ignore[dict-item]
        )
        env = {"A": "model-key", "P": "provider-key", "OPENAI_API_KEY": "env-key"}
        assert settings.api_key("a", environ=env) == "model-key"
        assert settings.api_key("b", environ=env) == "provider-key"
        assert settings.api_key("openai", environ=env) == "provider-key"
        assert Settings().api_key("openai", environ=env) == "env-key"

    def test_conventional_env_var_fallback(self) -> None:
        assert Settings().api_key("anthropic", environ={"ANTHROPIC_API_KEY": "k"}) == "k"
        assert Settings().api_key("ollama", environ={}) is None

    def test_required(self) -> None:
        with pytest.raises(MissingCredentialsError) as info:
            Settings().api_key("openai", environ={}, required=True)
        assert info.value.provider == "openai"

    def test_compatible_provider_uses_base_type_variable(self) -> None:
        settings = Settings(llm={"models": [{"id": "g", "model": "myvllm:llama", "type": "openai"}]})  # type: ignore[arg-type]
        assert settings.api_key("g", environ={"OPENAI_API_KEY": "k"}) == "k"


class TestSchemaErrors:
    def test_yaml_syntax_error_has_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "llm: [unclosed\n")
        assert info.value.line is not None and info.value.path.endswith("orqestra.yaml")

    def test_reference_inside_flow_mapping_is_a_clear_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "providers:\n  openai: {api_key: ${OPENAI_API_KEY}}\n")
        assert info.value.line == 2

    def test_top_level_must_be_mapping(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="mapping"):
            load(tmp_path, "- a\n- b\n")

    def test_unknown_field_reports_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "llm:\n  timeout: 5\n  retri: {max_attempts: 2}\n")
        assert info.value.line == 3 and "retri" in str(info.value)

    def test_wrong_type_reports_nested_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "llm:\n  retry:\n    max_attempts: lots\n")
        assert info.value.line == 3 and "llm.retry.max_attempts" in str(info.value)

    def test_error_inside_list_item_reports_its_line(self, tmp_path: Path) -> None:
        text = "llm:\n  models:\n    - id: a\n      model: openai:gpt-5\n    - id: b\n      model: openai:gpt-5\n      temperature: 9\n"
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, text)
        assert info.value.line == 7 and "temperature" in str(info.value)

    def test_error_from_overrides_has_no_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="environment or overrides"):
            load(tmp_path, overrides={"llm": {"timeout": -1}})

    def test_programmatic_errors_are_configuration_errors(self) -> None:
        with pytest.raises(ConfigurationError):
            Settings(run_timeout=-1)
        with pytest.raises(ConfigurationError, match="max_delay"):
            RetrySettings(initial_delay=5, max_delay=1)


class TestModelEntries:
    def test_id_defaults_to_model(self) -> None:
        entry = ModelEntry.from_dict({"model": "gpt-5"})
        assert entry.id == "gpt-5" and str(entry.ref) == "openai:gpt-5" and entry.provider == "openai"

    def test_id_cannot_contain_colon(self) -> None:
        with pytest.raises(ConfigurationError, match="not valid"):
            ModelEntry(id="a:b", model="openai:gpt-5")

    def test_unusable_model_reference_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            ModelEntry(id="x", model="mystery-model")

    def test_duplicate_ids_rejected(self) -> None:
        models = [{"id": "a", "model": "openai:gpt-5"}, {"id": "a", "model": "openai:gpt-5-mini"}]
        with pytest.raises(ConfigurationError, match="duplicate ids: a"):
            Settings(llm={"models": models})  # type: ignore[arg-type]

    def test_prefer_and_explicit_fallback_order_must_name_known_ids(self) -> None:
        models = [{"id": "a", "model": "openai:gpt-5"}]
        with pytest.raises(ConfigurationError, match="routing.prefer names unknown model id.*zzz"):
            Settings(llm={"models": models, "routing": {"prefer": ["zzz"]}})  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="fallback.order"):
            Settings(llm={"models": models, "fallback": {"order": ["a", "nope"]}})  # type: ignore[arg-type]

    def test_default_must_be_id_or_usable_reference(self) -> None:
        models = [{"id": "a", "model": "openai:gpt-5"}]
        Settings(llm={"models": models, "default": "a"})  # type: ignore[arg-type]
        Settings(llm={"models": models, "default": "anthropic:claude-x"})  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError):
            Settings(llm={"models": models, "default": "nonsense"})  # type: ignore[arg-type]

    def test_custom_model_capabilities(self) -> None:
        entry = ModelEntry.from_dict({"id": "v", "model": "vllm:llama", "capabilities": {"tools": True, "context_window": 8000}})
        assert entry.capabilities is not None and entry.capabilities.tools and entry.capabilities.context_window == 8000

    def test_price_overrides(self) -> None:
        entry = ModelEntry.from_dict({"id": "p", "model": "openai:gpt-5", "input_cost_per_mtok": 1.25, "output_cost_per_mtok": 10})
        assert (entry.input_cost_per_mtok, entry.output_cost_per_mtok) == (1.25, 10)


class TestResolution:
    def settings(self, tmp_path: Path) -> Settings:
        return load(tmp_path, FULL)

    def test_resolve_by_id_default_and_direct(self, tmp_path: Path) -> None:
        settings = self.settings(tmp_path)
        assert str(settings.resolve_model()) == "deepseek:deepseek-chat"  # first first-attempt candidate
        assert str(settings.resolve_model("strong")) == "openai:gpt-4o"
        assert str(settings.resolve_model("groq:llama-3.3-70b")) == "groq:llama-3.3-70b"
        assert str(settings.resolve_model("gpt-5")) == "openai:gpt-5"

    def test_llm_default_wins(self) -> None:
        settings = Settings(llm={"default": "b", "models": [{"id": "a", "model": "openai:gpt-5"}, {"id": "b", "model": "anthropic:claude-x"}]})  # type: ignore[arg-type]
        assert str(settings.resolve_model()) == "anthropic:claude-x"

    def test_no_models_no_default_raises(self) -> None:
        with pytest.raises(InvalidModelReferenceError, match="llm.default"):
            Settings().resolve_model()

    def test_default_provider_for_bare_names(self) -> None:
        assert str(Settings(default_provider="vllm").resolve_model("my-model")) == "vllm:my-model"

    def test_request_defaults_shared_then_per_model(self, tmp_path: Path) -> None:
        settings = self.settings(tmp_path)
        assert settings.request_defaults("cheap") == {"temperature": 0.2, "max_tokens": 1000}
        assert settings.request_defaults("strong") == {"temperature": 0.1, "max_tokens": 1000}
        assert settings.request_defaults("openai:gpt-4o") == {"temperature": 0.2, "max_tokens": 1000}  # not an id: shared only
        assert Settings().request_defaults() == {}

    def test_timeout_resolution(self) -> None:
        settings = Settings(
            llm={"timeout": 30, "models": [{"id": "a", "model": "openai:gpt-5", "timeout": 5}, {"id": "b", "model": "ollama:llama3"}]},  # type: ignore[arg-type]
            providers={"ollama": {"timeout": 120}},  # type: ignore[dict-item]
        )
        assert settings.timeout_for("a") == 5 and settings.timeout_for("b") == 120 and settings.timeout_for("openai:gpt-5") == 30
        assert Settings().timeout_for() == 60

    def test_primary_and_fallback_only_models(self, tmp_path: Path) -> None:
        llm = self.settings(tmp_path).llm
        assert [m.id for m in llm.primary_models()] == ["cheap", "balanced"]
        assert [m.id for m in llm.fallback_only_models()] == ["strong", "backup"]

    def test_without_prefer_every_enabled_model_is_primary(self) -> None:
        models = [{"id": "a", "model": "openai:gpt-5"}, {"id": "b", "model": "openai:gpt-5-mini", "enabled": False}]
        llm = Settings(llm={"models": models}).llm  # type: ignore[arg-type]
        assert [m.id for m in llm.primary_models()] == ["a"] and llm.fallback_only_models() == []


class TestErrorKinds:
    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (RateLimitError("x"), "rate_limit"),
            (ProviderTimeoutError("x"), "timeout"),
            (ProviderServerError("x"), "server_error"),
            (ProviderConnectionError("x"), "connection_error"),
            (AuthenticationError("x"), "auth_error"),
            (ContextWindowExceededError("x"), "context_length"),
            (QuotaExceededError("x"), "quota"),
            (InvalidResponseError("x"), "invalid_response"),
        ],
    )
    def test_classification(self, error: Exception, kind: str) -> None:
        assert kind in error_kinds(error)

    def test_stalled_stream_is_timeout_and_stream_error(self) -> None:
        assert error_kinds(StreamTimeoutError("x")) == {"timeout", "stream_error"}

    def test_unrelated_errors_have_no_kind(self) -> None:
        assert error_kinds(ValueError("x")) == frozenset() and error_kinds(ToolExecutionError("x")) == frozenset()


class TestRetryAndFallbackPolicy:
    def test_explicit_retry_on(self) -> None:
        retry = RetrySettings(retry_on=["rate_limit", "timeout"])  # type: ignore[arg-type]
        assert retry.should_retry(RateLimitError("x")) and retry.should_retry(ProviderTimeoutError("x"))
        assert not retry.should_retry(ProviderServerError("x")) and not retry.should_retry(AuthenticationError("x"))

    def test_auto_follows_error_flags(self) -> None:
        retry = RetrySettings()
        assert retry.retry_on == "auto"
        assert retry.should_retry(RateLimitError("x")) and not retry.should_retry(AuthenticationError("x"))
        assert not retry.should_retry(ValueError("x"))

    def test_single_value_and_none_accepted(self) -> None:
        assert RetrySettings(retry_on="timeout").retry_on == ("timeout",)  # type: ignore[arg-type]
        assert RetrySettings(retry_on=None).retry_on == "auto"  # type: ignore[arg-type]

    def test_unknown_kind_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            RetrySettings(retry_on=["gremlins"])  # type: ignore[arg-type]

    def test_fallback_explicit_on(self) -> None:
        fallback = FallbackSettings(on=["auth_error", "context_length"])  # type: ignore[arg-type]
        assert fallback.should_fallback(AuthenticationError("x")) and fallback.should_fallback(ContextWindowExceededError("x"))
        assert not fallback.should_fallback(RateLimitError("x"))

    def test_fallback_auto_and_disabled(self) -> None:
        assert FallbackSettings().should_fallback(AuthenticationError("x"))  # fallback_eligible
        assert not FallbackSettings(enabled=False).should_fallback(AuthenticationError("x"))

    def test_fallback_order_forms(self) -> None:
        assert FallbackSettings(order="cost").order == "cost"
        assert FallbackSettings(order=["a", "b"]).order == ("a", "b")  # type: ignore[arg-type]
        assert FallbackSettings(order="solo").order == ("solo",)  # type: ignore[arg-type]
        assert FallbackSettings(order=None).order == "priority"  # type: ignore[arg-type]


class TestBudgetAndTelemetry:
    def test_new_budget(self, tmp_path: Path) -> None:
        budget = load(tmp_path, FULL).new_budget("tenant")
        assert isinstance(budget, Budget) and budget.max_cost_usd == 1.5 and budget.name == "tenant"
        assert Settings().new_budget() is None

    def test_parent_budget(self) -> None:
        parent = Budget(max_cost_usd=5)
        budget = Settings(budget={"max_llm_calls": 3}).new_budget(parent=parent)  # type: ignore[arg-type]
        assert budget is not None and budget.parent is parent

    def test_telemetry_defaults_protect_privacy(self) -> None:
        telemetry = Settings().telemetry
        assert telemetry.capture_content is False and "authorization" in telemetry.redact_keys

    def test_sqlite_path(self, tmp_path: Path) -> None:
        telemetry = Settings().telemetry
        assert telemetry.resolved_sqlite_path(tmp_path) == tmp_path / "orqestra.db"
        assert "~" not in str(telemetry.resolved_sqlite_path())


class TestRetryDelay:
    def test_exponential_and_capped(self) -> None:
        retry = RetrySettings(initial_delay=1, backoff_factor=2, max_delay=5, jitter=0)
        assert [retry.delay_for(n) for n in (1, 2, 3, 4)] == [1, 2, 4, 5]

    def test_linear_and_fixed(self) -> None:
        assert [RetrySettings(backoff="linear", initial_delay=2, jitter=0).delay_for(n) for n in (1, 2, 3)] == [2, 4, 6]
        assert [RetrySettings(backoff="fixed", initial_delay=2, jitter=0).delay_for(n) for n in (1, 2, 3)] == [2, 2, 2]

    def test_jitter_flag_and_range(self) -> None:
        assert RetrySettings(jitter=True).jitter == 0.2 and RetrySettings(jitter=False).jitter == 0
        retry = RetrySettings(initial_delay=10, max_delay=100, jitter=0.2)
        assert retry.delay_for(1, random_value=0.0) == pytest.approx(8)
        assert retry.delay_for(1, random_value=0.5) == pytest.approx(10)
        assert retry.delay_for(1, random_value=1.0) == pytest.approx(12)

    def test_retry_after(self) -> None:
        retry = RetrySettings(initial_delay=1, jitter=0, max_retry_after=30)
        assert retry.delay_for(1, retry_after=10) == 10
        assert retry.delay_for(1, retry_after=500) == 30
        assert RetrySettings(initial_delay=1, jitter=0, respect_retry_after=False).delay_for(1, retry_after=10) == 1

    def test_attempt_starts_at_one(self) -> None:
        with pytest.raises(ValueError):
            RetrySettings().delay_for(0)


class TestMergeAndGlobal:
    def test_deep_merge(self) -> None:
        assert deep_merge({"a": {"x": 1, "y": 2}, "b": 1}, {"a": {"y": 3}, "c": 4}) == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}

    def test_merged(self) -> None:
        settings = Settings(llm={"retry": {"max_attempts": 5}})  # type: ignore[arg-type]
        updated = settings.merged({"llm": {"retry": {"jitter": 0.1}, "timeout": 9}})
        assert updated.llm.retry.max_attempts == 5 and updated.llm.retry.jitter == 0.1 and updated.llm.timeout == 9
        assert settings.llm.timeout == 60

    def test_merged_keeps_secrets_and_models(self) -> None:
        settings = Settings(llm={"models": [{"id": "a", "model": "openai:gpt-5", "api_key": "sk-secret-value-0001"}]})  # type: ignore[arg-type]
        updated = settings.merged({"llm": {"timeout": 5}})
        assert updated.api_key("a", environ={}) == "sk-secret-value-0001" and updated.llm.timeout == 5

    def test_global_settings(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ORQESTRA_HOME", str(tmp_path / "h"))
        monkeypatch.delenv("ORQESTRA_CONFIG", raising=False)
        reset_settings()

        try:
            first = get_settings()
            assert get_settings() is first
            changed = configure(llm={"default": "openai:gpt-5"}, budget={"max_cost_usd": 3})
            assert get_settings() is changed and changed.budget.max_cost_usd == 3 and changed.llm.default == "openai:gpt-5"
            assert configure(Settings()).llm.default is None
        finally:
            reset_settings()


class TestShippedExample:
    def test_llm_example_file_loads_and_means_what_it_says(self) -> None:
        path = Path(__file__).resolve().parents[3] / "llm.example.yml"
        settings = load_settings(path, environ={}, search=False)
        assert [m.id for m in settings.llm.models] == ["cheap", "balanced", "strong", "backup"]
        assert settings.llm.retry.retry_on == ("rate_limit", "timeout", "server_error", "connection_error")
        assert settings.request_defaults("strong")["temperature"] == 0.1


def test_a_computer_without_a_home_folder_still_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Some containers and cloud functions have no home folder; Orqestra must not crash there."""

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", no_home)
    write(tmp_path, "llm:\n  timeout: 7\n")

    assert load_settings(environ={}, cwd=tmp_path).llm.timeout == 7
    assert load_settings(environ={"ORQESTRA_HOME": str(tmp_path / "h")}, cwd=tmp_path).llm.timeout == 7

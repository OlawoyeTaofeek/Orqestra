"""Tests for orqestra.core.settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from orqestra.core.context import Budget
from orqestra.core.errors import (
    ConfigFileError,
    ConfigurationError,
    ConfigurationReferenceCycleError,
    EnvironmentVariableMissingError,
    InvalidModelReferenceError,
    MissingCredentialsError,
    SecretInConfigError,
)
from orqestra.core.settings import (
    ModelRef,
    RetrySettings,
    Settings,
    configure,
    deep_merge,
    expand_env,
    get_settings,
    infer_provider,
    load_settings,
    parse_model_ref,
    reset_settings,
)

FULL = """\
default_model: smart
models:
  fast: openai:gpt-5-mini
  smart:
    model: anthropic:claude-sonnet-5-5
    temperature: 0.2
    max_tokens: 2000
providers:
  openai:
    api_key: ${OPENAI_API_KEY}
  groq:
    type: openai
    base_url: https://api.groq.com/openai/v1
    api_key: ${GROQ_API_KEY}
  ollama:
    base_url: http://localhost:11434
retry:
  max_attempts: 4
fallback:
  chains:
    smart: [fast]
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
        assert settings.default_model is None and settings.retry.max_attempts == 3
        assert settings.source_files == () and not settings.budget.has_limits

    def test_full_file(self, tmp_path: Path) -> None:
        settings = load(tmp_path, FULL)
        assert settings.source_files == (str(tmp_path / "orqestra.yaml"),)
        assert settings.retry.max_attempts == 4 and settings.budget.max_cost_usd == 1.5
        assert settings.models["fast"].model == "openai:gpt-5-mini"  # string shorthand
        assert settings.provider("groq").type == "openai"

    def test_empty_file_is_fine(self, tmp_path: Path) -> None:
        assert load(tmp_path, "").default_model is None

    def test_project_file_found_in_parent_directory(self, tmp_path: Path) -> None:
        write(tmp_path, "default_model: openai:gpt-5\n")
        sub = tmp_path / "a" / "b"
        sub.mkdir(parents=True)
        assert load(tmp_path, None, cwd=sub).default_model == "openai:gpt-5"

    def test_user_file_then_project_file_override(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        (home / "config.yaml").write_text("timeout: 10\nretry: {max_attempts: 9, initial_delay: 1}\n")
        write(tmp_path, "retry: {max_attempts: 2}\n")
        settings = load(tmp_path, None, home=home)
        assert settings.timeout == 10 and settings.retry.max_attempts == 2 and settings.retry.initial_delay == 1
        assert len(settings.source_files) == 2

    def test_explicit_path(self, tmp_path: Path) -> None:
        path = write(tmp_path, "timeout: 5\n", "custom.yaml")
        assert load_settings(path, environ={}, search=False).timeout == 5

    def test_missing_explicit_path(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="does not exist"):
            load_settings(tmp_path / "nope.yaml", environ={})

    def test_orqestra_config_env_var(self, tmp_path: Path) -> None:
        path = write(tmp_path, "timeout: 7\n", "elsewhere.yaml")
        assert load(tmp_path, None, environ={"ORQESTRA_CONFIG": str(path)}).timeout == 7
        with pytest.raises(ConfigFileError):
            load(tmp_path, None, environ={"ORQESTRA_CONFIG": str(tmp_path / "gone.yaml")})

    def test_env_overrides_file(self, tmp_path: Path) -> None:
        env = {
            "ORQESTRA_RETRY__MAX_ATTEMPTS": "7",
            "ORQESTRA_BUDGET__MAX_COST_USD": "2.5",
            "ORQESTRA_DEFAULT_MODEL": "openai:gpt-5",
            "ORQESTRA_TELEMETRY__CAPTURE_CONTENT": "true",
            "ORQESTRA_HOME": "/ignored",
            "UNRELATED": "x",
        }
        settings = load(tmp_path, FULL, environ=env)
        assert settings.retry.max_attempts == 7 and settings.budget.max_cost_usd == 2.5
        assert settings.default_model == "openai:gpt-5" and settings.telemetry.capture_content is True

    def test_overrides_beat_env(self, tmp_path: Path) -> None:
        settings = load(tmp_path, FULL, environ={"ORQESTRA_TIMEOUT": "5"}, overrides={"timeout": 99, "retry": {"jitter": 0}})
        assert settings.timeout == 99 and settings.retry.jitter == 0 and settings.retry.max_attempts == 4

    def test_env_reference_expanded_in_plain_fields(self, tmp_path: Path) -> None:
        text = "providers:\n  ollama:\n    base_url: ${HOST:-http://localhost}:11434\n"
        assert load(tmp_path, text).provider("ollama").base_url == "http://localhost:11434"
        assert load(tmp_path, text, environ={"HOST": "http://box"}).provider("ollama").base_url == "http://box:11434"

    def test_missing_env_reference_in_plain_field(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="NOPE"):
            load(tmp_path, "providers:\n  x:\n    base_url: ${NOPE}\n")


class TestSecrets:
    def test_plaintext_key_refused_with_file_and_line(self, tmp_path: Path) -> None:
        text = "default_model: openai:gpt-5\nproviders:\n  openai:\n    api_key: hunter2\n"
        with pytest.raises(SecretInConfigError) as info:
            load(tmp_path, text)
        assert info.value.field == "providers.openai.api_key" and info.value.line == 4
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

    def test_secrets_allowed_from_env_and_overrides(self, tmp_path: Path) -> None:
        settings = load(tmp_path, overrides={"providers": {"openai": {"api_key": "sk-literal-from-code-123"}}})
        assert settings.api_key("openai", environ={}) == "sk-literal-from-code-123"

    def test_reference_stays_lazy_and_hidden(self, tmp_path: Path) -> None:
        settings = load(tmp_path, FULL)  # GROQ/OPENAI keys unset: loading still works
        assert "OPENAI_API_KEY" not in repr(settings.provider("openai"))
        assert settings.to_dict(mode="json")["providers"]["openai"]["api_key"] != "${OPENAI_API_KEY}"
        assert settings.api_key("openai", environ={"OPENAI_API_KEY": "sk-1"}) == "sk-1"
        with pytest.raises(EnvironmentVariableMissingError):
            settings.api_key("groq", environ={})


class TestApiKey:
    def test_conventional_env_var_fallback(self) -> None:
        settings = Settings()
        assert settings.api_key("anthropic", environ={"ANTHROPIC_API_KEY": "k"}) == "k"
        assert settings.api_key("ollama", environ={}) is None

    def test_required(self) -> None:
        with pytest.raises(MissingCredentialsError) as info:
            Settings().api_key("openai", environ={}, required=True)
        assert info.value.provider == "openai"

    def test_compatible_provider_uses_base_type_variable(self) -> None:
        settings = Settings(providers={"myvllm": {"type": "openai"}})  # type: ignore[dict-item]
        assert settings.api_key("myvllm", environ={"OPENAI_API_KEY": "k"}) == "k"


class TestSchemaErrors:
    def test_yaml_syntax_error_has_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "retry: [unclosed\n")
        assert info.value.line is not None and info.value.path.endswith("orqestra.yaml")

    def test_top_level_must_be_mapping(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="mapping"):
            load(tmp_path, "- a\n- b\n")

    def test_unknown_field_reports_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "timeout: 5\nretri: {max_attempts: 2}\n")
        assert info.value.line == 2 and "retri" in str(info.value)

    def test_wrong_type_reports_nested_line(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError) as info:
            load(tmp_path, "retry:\n  max_attempts: lots\n")
        assert info.value.line == 2 and "retry.max_attempts" in str(info.value)

    def test_error_from_overrides_has_no_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigFileError, match="environment or overrides"):
            load(tmp_path, overrides={"timeout": -1})

    def test_programmatic_errors_are_configuration_errors(self) -> None:
        with pytest.raises(ConfigurationError):
            Settings(timeout=-1)
        with pytest.raises(ConfigurationError, match="max_delay"):
            RetrySettings(initial_delay=5, max_delay=1)


class TestResolution:
    def settings(self, tmp_path: Path) -> Settings:
        return load(tmp_path, FULL)

    def test_resolve_default_alias_and_direct(self, tmp_path: Path) -> None:
        settings = self.settings(tmp_path)
        assert str(settings.resolve_model()) == "anthropic:claude-sonnet-5-5"
        assert str(settings.resolve_model("fast")) == "openai:gpt-5-mini"
        assert str(settings.resolve_model("groq:llama-3.3-70b")) == "groq:llama-3.3-70b"
        assert str(settings.resolve_model("gpt-5")) == "openai:gpt-5"

    def test_no_default_raises(self) -> None:
        with pytest.raises(InvalidModelReferenceError, match="default_model"):
            Settings().resolve_model()

    def test_alias_chain_and_defaults(self) -> None:
        settings = Settings(models={"a": "b", "b": {"model": "openai:gpt-5", "temperature": 0.1}})  # type: ignore[dict-item]
        assert str(settings.resolve_model("a")) == "openai:gpt-5"
        assert settings.request_defaults("a") == {"temperature": 0.1}
        assert settings.request_defaults("openai:gpt-5") == {}
        assert Settings().request_defaults() == {}

    def test_request_defaults_from_file(self, tmp_path: Path) -> None:
        assert self.settings(tmp_path).request_defaults() == {"temperature": 0.2, "max_tokens": 2000}

    def test_alias_cycle(self) -> None:
        settings = Settings(models={"a": "b", "b": "c", "c": "a"})  # type: ignore[dict-item]
        with pytest.raises(ConfigurationReferenceCycleError) as info:
            settings.resolve_model("a")
        assert info.value.cycle == ["a", "b", "c", "a"]

    def test_default_provider_for_bare_names(self) -> None:
        settings = Settings(default_provider="vllm")
        assert str(settings.resolve_model("my-model")) == "vllm:my-model"

    def test_fallbacks(self, tmp_path: Path) -> None:
        settings = self.settings(tmp_path)
        assert [str(r) for r in settings.fallbacks_for()] == ["openai:gpt-5-mini"]
        assert settings.fallbacks_for("fast") == []
        by_ref = Settings(fallback={"chains": {"openai:gpt-5": "anthropic:claude-sonnet-5-5"}})  # type: ignore[arg-type]
        assert [str(r) for r in by_ref.fallbacks_for("openai:gpt-5")] == ["anthropic:claude-sonnet-5-5"]

    def test_fallback_default_limit_and_disable(self) -> None:
        chain = ("openai:gpt-5", "anthropic:claude-x", "gemini:gemini-2.5-pro")
        settings = Settings(fallback={"default": chain, "max_fallbacks": 2})  # type: ignore[arg-type]
        assert len(settings.fallbacks_for("groq:llama")) == 2
        assert Settings(fallback={"default": chain, "enabled": False}).fallbacks_for("x:y") == []  # type: ignore[arg-type]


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
        retry = RetrySettings(initial_delay=1, backoff=2, max_delay=5, jitter=0)
        assert [retry.delay_for(n) for n in (1, 2, 3, 4)] == [1, 2, 4, 5]

    def test_jitter_range(self) -> None:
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
        settings = Settings(retry={"max_attempts": 5})  # type: ignore[arg-type]
        updated = settings.merged({"retry": {"jitter": 0.1}, "timeout": 9})
        assert updated.retry.max_attempts == 5 and updated.retry.jitter == 0.1 and updated.timeout == 9 and settings.timeout == 60

    def test_merged_keeps_secrets(self) -> None:
        settings = Settings(providers={"openai": {"api_key": "sk-secret-value-0001"}})  # type: ignore[dict-item]
        assert settings.merged({"timeout": 5}).api_key("openai", environ={}) == "sk-secret-value-0001"

    def test_global_settings(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ORQESTRA_HOME", str(tmp_path / "h"))
        monkeypatch.delenv("ORQESTRA_CONFIG", raising=False)
        reset_settings()

        try:
            first = get_settings()
            assert get_settings() is first
            changed = configure(default_model="openai:gpt-5", budget={"max_cost_usd": 3})
            assert get_settings() is changed and changed.budget.max_cost_usd == 3
            assert configure(Settings()).default_model is None
        finally:
            reset_settings()
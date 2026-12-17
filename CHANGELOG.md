# Changelog

All notable changes to Orqestra. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the public API;
every such change is listed here.

## [Unreleased]

### Added
- Models: one client for OpenAI, Anthropic, Gemini, Together, Groq, DeepSeek, Mistral, Fireworks, xAI, Moonshot, Qwen,
  OpenRouter, Hugging Face, Ollama and any OpenAI-compatible server; streaming; typed output; images and files in
  messages; cost on every answer.
- Routing by priority or cost, retries, and fallback to another model, also for a stream until its first content.
- Budgets and deadlines for a run.
- Tools from Python functions, `run_tools`, and `ToolLoop` with step and cost limits and loop detection.
- Approvals before a tool runs, permission rules (`ReadOnly`, `CallLimit`, `ArgumentGuard` ...), guardrails, events.
- Payment safety: a side-effecting tool is never retried by itself, and a lost reply stops the run as "outcome unknown".
- API keys are removed from provider error messages.
- A warning when a model used its whole token limit on thinking and returned no answer.
- HTTPS trusts the certificates the operating system trusts, so Orqestra works behind an antivirus or a company network
  that inspects HTTPS. Certificates are still checked.
- `oq.testing.FakeProvider` for tests without a network.
- Five examples, a quickstart, a provider guide and a 24-lesson notebook.

### Changed
- The top level of `orqestra` holds the 45 everyday names. Everything else moved into modules: `oq.errors`,
  `oq.events`, `oq.messages`, `oq.testing` ... (see `docs/api.md`). The old names still work and warn with their new
  place until version 0.2.

### Fixed
- Input guardrails now run on plain `chat` and `stream` calls and on older messages; before, they ran only inside
  `ToolLoop`, so private data could reach the model. A redaction keeps the images and files of the message.
- Together's "model not available" answer moves on to the next model instead of stopping.
- Orqestra no longer fails to start on a computer without a home folder (some containers and cloud functions).

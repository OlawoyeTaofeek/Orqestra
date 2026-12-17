# Orqestra Cloud: architecture

**Status: design, nothing built.** Written 2026-10-23. It extends `ROADMAP.md` Stage 10 (cloud), Stage 11 (fine-tuning and hosting) and the Stage 5 tracing contract, and it follows `HARDENING.md` (shared-state interfaces, durability, security audit). Additions only: no current public signature changes.

**How to read the evidence in this file.** Statements marked **[verified]** come from the vendor's own documentation, opened on 2026-10-23 (Langfuse self-hosting docs, LangSmith architectural overview and scaling article; links at the end). Statements marked **[from memory]** are general knowledge of how other tools work and should be checked against their docs before we rely on them. Numbers marked **target** are goals to measure, not results.

**Document set** (read in this order): `ROADMAP.md` (what and when) · `TOOLKIT_USAGE.md` (toolkit and Agent signature, naming) · `HARNESS_USAGE.md` (deep-agent harness) · `TRACING_USAGE.md` (client, traces, local and cloud, how to use) · `TRACING_REFERENCE.md` (every type, argument, store schema, wire format) · `CLOUD_ARCHITECTURE.md` (cloud design) · `FRAMEWORK_INTEGRATIONS.md` (observe and deploy agents built with other frameworks, later layer) · `HARDENING.md` (what must be tested before each gate). Where two files disagree, `ROADMAP.md` wins and the other file gets fixed.

---

> Ingest request/response contract, limits and status handling: `TRACING_REFERENCE.md` section 9. Build the server against it.
>
> Traces from agents built with other frameworks arrive as OTLP and are converted to the same span schema: `FRAMEWORK_INTEGRATIONS.md`.

## 1. Purpose and principles

The cloud is where Orqestra becomes a platform: observe (traces, evals), gateway (one OpenAI-compatible endpoint), deploy (agents as endpoints, durable runs), and train (fine-tune, host models). The open-source SDK stays complete without it.

Principles, in order of priority:

1. **Same schema everywhere.** The cloud stores the same spans, events and run records the SDK writes locally. The trace page is one component for local and cloud. The cloud adds scale, teams and analysis, never data the local build could not show.
2. **Local first, cloud optional.** Every SDK feature works offline. The cloud is switched on by configuration (`ORQESTRA_API_KEY`, an exporter), never by code changes.
3. **Never in the way of a run.** Telemetry is asynchronous, batched, retried and droppable. A slow or dead cloud must not slow or fail a customer's agent run. (Gateway calls are the exception: there the gateway is in the request path, so it is built for availability.)
4. **Boring, replaceable infrastructure.** Postgres, ClickHouse, Redis-compatible cache and queue, S3-compatible object storage, Kubernetes. No component that only one vendor sells. A customer can run the same stack in their own cloud.
5. **Tenant isolation by construction.** The tenant comes from the authenticated key, never from request content or from the model. Every query, queue message and file path carries a workspace id.
6. **Fail closed on security, fail open on telemetry.** Auth, budgets, approvals and guardrails block when unsure. Trace ingestion and dashboards degrade instead of failing.
7. **Durable by default.** Every accepted event is persisted before it is acknowledged as processed, so a restart loses nothing.
8. **Modular monolith first.** Few deployables, clear internal boundaries, split only when load or team size demands it.
9. **Everything is observable and replayable.** The platform traces itself with Orqestra's own tracing. Raw events can be replayed to rebuild any derived store.
10. **Sovereignty is a feature.** Large African banks, telcos and governments will ask where data lives. Region choice, customer-managed keys and a self-hosted data plane are designed in from the start.

---

## 2. What similar platforms do, and what we take

| Platform | What it shows (evidence) | What we take | What we do differently |
|---|---|---|---|
| **Langfuse** | **[verified]** Web (UI and API) and Worker (async processing) services; PostgreSQL for transactional data; ClickHouse for traces, observations and scores; Redis/Valkey for cache and queue; S3/blob for incoming events, multimodal inputs and exports. Ingestion: the web service writes the batch to S3, puts only a reference on the Redis queue, and a worker loads it into ClickHouse. The queue absorbs spikes; S3-first means events survive a temporary database outage; keys and prompts are cached in Redis; long migrations run as background jobs. Compose is for local use only; production uses Kubernetes, Helm or a cloud. | The S3-first, queue, worker, ClickHouse pattern for ingestion; Postgres for metadata; Redis for cache; background migrations; Compose for local only | One span schema shared with the local SQLite store; budgets, approvals and run state live in the platform, not only observability |
| **LangSmith** | **[verified]** Frontend (Nginx, the only exposed component), Backend (CRUD API, prepares traces for ingestion), Queue (accepts traces and feedback, persists asynchronously, checks integrity, retries), Platform backend (auth, run ingestion, high-volume work), Playground, a sandboxed code-execution service, ClickHouse for traces and feedback, PostgreSQL for everything else, Redis/Valkey for queue and cache, blob storage for large artifacts. Production advice: external managed Postgres and Redis, replicated ClickHouse (ZooKeeper), blob storage, horizontal autoscaling of backend, platform backend and queue, export the platform's own logs and metrics. An optional columnar store built for agent traces exists on newer versions. | Expose only the front door; managed datastores; blob offload for large payloads; autoscale ingestion workers; sandboxed code execution as its own service; platform observes itself | Open-core SDK that runs fully offline; gateway and durable agent runtime as first-class planes |
| **Arize Phoenix and Arize AX** | **[from memory]** Phoenix ingests OpenTelemetry traces using OpenInference attributes; runs locally with a file or SQL database and in a container with Postgres. AX is the hosted product. | OTLP intake so apps not built on Orqestra can send traces; optional OpenInference attribute mapping | Our schema is the source of truth; OpenInference is an export option |
| **LLM gateways** (LiteLLM proxy, Portkey, Helicone and similar) | **[from memory]** Virtual keys per team or user, budgets, rate limits, fallbacks, load balancing, caching, request logging, a Postgres database for keys and spend, Redis for rate limits. | Virtual keys, per-key budgets and limits, fallbacks, shared health and budget state across pods | Routing, retry, fallback, cost and routing-reason records already exist in the SDK core and are reused as the gateway engine, so SDK and gateway behave identically |
| **Durable execution engines** (Temporal and similar) | **[from memory]** Workflow state is persisted as history; workers pull tasks from queues; timers and signals let a workflow wait for days; activities are retried with idempotency. | Worker pull model, leases, persisted history, long timers, idempotent activities | Built on Orqestra's `EventStore` and `Checkpointer` with agent-specific concepts (approvals, handoffs, budgets); no separate workflow product to operate |

Take the lessons, write our own implementation. No code is copied from any of these.

---

## 3. System map

```
                          Internet
                             |
                    +--------+---------+
                    |  Edge: CDN, WAF  |   TLS, DDoS, bot limits
                    +--------+---------+
                             |
        +--------------------+--------------------+--------------------+
        |                    |                    |                    |
 +------+-----+      +-------+------+     +-------+------+     +-------+------+
 | Console    |      | Control API  |     | Ingest API   |     | Gateway      |
 | (web UI)   |      | accounts,    |     | spans, scores|     | /v1/chat...  |
 |            |      | keys, deploy |     | OTLP         |     | /v1/responses|
 +------+-----+      +-------+------+     +-------+------+     +-------+------+
        |                    |                    |                    |
        |                    |             +------+------+             |
        |                    |             | Object store|  raw events |
        |                    |             | (S3 compat.)|<------------+ (logged payloads if enabled)
        |                    |             +------+------+
        |                    |                    | reference
        |                    |             +------+------+
        |                    |             | Queue       |
        |                    |             +------+------+
        |                    |                    |
 +------+-----+      +-------+------+     +-------+------+     +--------------+
 | Query API  |      | Postgres     |     | Workers:     |     | Run workers  |
 | (traces,   |      | metadata,    |     | ingest, eval,|     | deployed     |
 | dashboards)|      | runs, keys,  |     | billing,     |     | agents,      |
 +------+-----+      | approvals    |     | schedules    |     | sandboxes    |
        |            +--------------+     +-------+------+     +------+-------+
        |                                         |                   |
        +-------------------+---------------------+-------------------+
                            |
                     +------+------+                  +--------------------+
                     | ClickHouse  |                  | Training + serving |
                     | spans,      |                  | GPU pool: jobs,    |
                     | scores,     |                  | model engines      |
                     | usage       |                  | behind the gateway |
                     +-------------+                  +--------------------+
```

Planes:

| Plane | Job | Load shape | Failure effect |
|---|---|---|---|
| **Edge** | TLS, WAF, rate limits, routing | spiky | everything unreachable |
| **Control plane** | accounts, workspaces, keys, deployments config, billing | low volume, strict correctness | cannot change settings; running traffic continues |
| **Observability plane** | ingest, store and query traces, scores, evals | very high write, bursty | traces delayed or buffered at the SDK; runs unaffected |
| **Gateway plane** | OpenAI-compatible model endpoint | latency sensitive, high QPS | customer model calls fail unless they use the SDK's own fallback |
| **Runtime plane** | durable agent runs, approvals, schedules, sandboxes | long-running, queue driven | runs pause and resume; nothing lost |
| **Training and serving plane** | fine-tune jobs, hosted models | GPU, batch plus latency | jobs wait; hosted models fall back to a provider model |

---

## 4. Data stores: what lives where

| Store | Holds | Why this one | Notes |
|---|---|---|---|
| **PostgreSQL** (managed, multi-AZ, point-in-time recovery) | accounts, workspaces, roles, API key hashes, deployments, run records and checkpoints, approvals, schedules, datasets and prompt versions (metadata), billing ledger, audit log | transactions, constraints, mature tooling | partition large tables (runs, audit) by time; row-level security keyed on workspace id as a second line of defence |
| **ClickHouse** (replicated) | spans, events, scores, usage and cost facts | columnar, fast aggregates over billions of rows **[verified: Langfuse and LangSmith both use it for traces]** | order by (workspace, project, time); partition by month; TTL by plan; materialised views for dashboards; store large payloads by reference |
| **Redis or Valkey** (managed) | rate limiter and budget counters, health and circuit-breaker state, cache (keys, prompts, price table), short queues | atomic counters and low latency | implements the `HealthStore`, `BudgetStore`, `RateLimiter` interfaces from `HARDENING.md` section A; nothing here is the only copy of important data |
| **Object storage** (S3-compatible) | raw ingest batches, large prompts and responses, files, images, exports, model artifacts, training data, sandbox snapshots | cheap, durable, replayable | encrypted with per-workspace keys; lifecycle rules; this is the replay source for rebuilding ClickHouse |
| **Queue** | ingest jobs, eval jobs, run tasks, billing events | decouple spikes from databases | start with Redis streams (or a Postgres-backed queue for run tasks that need transactions); revisit a log system (Kafka or Redpanda) only when throughput or fan-out needs it. **Decision D1** |

Rule: any derived store (ClickHouse tables, caches, search) can be rebuilt from Postgres and object storage. Never make a cache the only copy.

---

## 5. Observability pipeline (traces, scores, evals)

### 5.1 Path of a span

1. **SDK exporter** collects spans (same schema as the local store), redacts, batches (by count or time), compresses, sends over HTTPS with an idempotency key per batch, and retries with backoff. A bounded in-memory buffer (optionally spilled to local disk) drops oldest data when full and counts drops. It never blocks the run.
2. **Ingest API** (stateless): authenticate the key (ingest scope), find workspace and project, validate schema version and size limits, apply the workspace's rate limit, write the raw batch to object storage, enqueue a reference, and answer `202 Accepted`. Because the batch is stored before it is acknowledged, a database outage does not lose events **(same pattern as Langfuse [verified])**.
3. **Workers** read from the queue: normalise, check redaction rules again (defence in depth), compute cost from the shared price table (versioned, so an old trace keeps the price it was billed at), attach workspace metadata, write to ClickHouse in large batches, update Postgres summaries, and emit usage events for billing.
4. **Query API** reads ClickHouse for lists, filters and aggregates and Postgres for metadata; large payloads are fetched from object storage on demand when a span is opened.
5. **Trace assembly happens at read time.** Spans arrive separately and may be late or out of order; each carries `trace_id`, `span_id` and `parent_id`, and the tree is built when displayed. A trace is marked complete when its root span has ended and a quiet period has passed.

### 5.2 Rules

- **Idempotent**: duplicate batches and duplicate spans (same `span_id` and version) do not create duplicates; a later version of a span replaces an earlier one (spans are updated when they end).
- **Backpressure**: per-workspace rate limits and quotas return `429` with `Retry-After`; the SDK honours it. Queue depth and ingest lag are alerts.
- **Schema versioning**: every batch carries a schema version; workers accept the current and previous versions; unknown fields are kept in an extension map, never dropped.
- **Replay**: a worker can reprocess any time range from raw object storage (for a bug fix, a new field or a changed price table).
- **Privacy modes** per project: `full` (prompts and outputs stored), `metadata` (names, timings, tokens, cost, no content), `none` (nothing leaves except counters). Redaction patterns are configured per project and run in the SDK before sending. Customer-managed keys can encrypt payloads.
- **Retention**: per plan and per project; ClickHouse TTL and object lifecycle rules; "delete this user's data" propagates by user id and trace id tags to every store, including raw objects.
- **Scores and feedback** arrive from the UI, the SDK, evaluators and annotation queues; all are rows in the same score table with source and author.

### 5.2b OTLP ingest for other frameworks

A second front door on the same ingest service: `POST /v1/otlp/v1/traces` (OTLP over HTTP, protobuf or JSON, gzip). Steps 2 to 5 of section 5.1 are unchanged: authenticate (scope `ingest:otlp`), store the raw batch in object storage, answer, and let workers do the rest. The only new worker stage is a **mapper**: it detects the convention (OpenInference, GenAI, `claude_code.*`, generic), converts to `Span` with `source`, `framework` and `fidelity`, applies the project's privacy mode and redaction again server-side (we do not trust the sender's settings), computes cost from the price table, and holds children whose parent has not arrived for a quiet period. Mapper tables are versioned data and replayable from raw storage, so a mapper fix can reprocess old batches. Full design and tests: `FRAMEWORK_INTEGRATIONS.md`.

### 5.3 Online evals

Sampling rules (by project, tag, route, rate) enqueue evaluator jobs. Evaluators run in worker pods (LLM judges call the gateway with a platform key and a spend cap; code evaluators run in the sandbox service). Results are written back as scores on the span or trace. Judge cost is recorded and capped per workspace.

### 5.4 Targets (to measure, not promises)

| Item | Target |
|---|---|
| Ingest API accept latency, p99 | under 300 ms |
| Time from span end to visible in UI, p95 | under 15 s |
| Ingest availability | 99.9% monthly |
| Trace open (1,000 spans), p95 | under 1 s |
| Data loss after a 200 | none (raw batch is durable) |

---

## 6. Model Gateway

> **Added 2026-10-29:** the gateway is also shipped as the open source, self-hosted **Orqestra Proxy** (`orq proxy`, one container with Postgres and Redis), built on the same `LLM`, routing, limiter, `Budget`, guardrail and tracing code as the SDK. The cloud gateway is the same server run for you. Feature list and build order: `ROADMAP.md` section 10.0. How it looks in an app: `PROXY_USAGE.md`.

An OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`) in front of all providers and hosted models, using the same routing, retry, fallback and cost code as the SDK (one implementation, tested once).

**Request path**
1. Authenticate the **virtual key** (hash lookup in Redis cache, Postgres source of truth): workspace, project, scopes, allowed models, spend and rate limits.
2. **Admission**: rate limit and budget check on shared counters (`RateLimiter`, `BudgetStore`); reserve an estimated cost before the call, settle with actual usage after.
3. **Route**: choose model and provider by the key's policy (priority, cost, latency, escalation), consulting shared health (`HealthStore`) and circuit breakers.
4. **Call the provider** using the workspace's own provider key (bring your own key) or Orqestra's pooled key (resold, metered). Stream responses through without buffering; set per-provider timeouts; retry and fall back on failure as configured.
5. **Settle**: compute cost, update counters, emit a span and a usage event asynchronously. A failure here never fails the response.

**Design rules**
- Stateless pods behind a load balancer; all shared state in Redis and Postgres; horizontal autoscaling on in-flight requests, not CPU.
- Provider keys are stored encrypted with envelope encryption (a KMS key per workspace); decrypted only in memory in the gateway; never returned by any API; never in a trace.
- Content logging follows the project's privacy mode; the default for gateway traffic is `metadata`.
- Semantic or exact cache is off by default, per-tenant, and never serves one tenant's answer to another.
- Admin and ingest keys are different from gateway keys; scopes are enforced server-side.
- Idempotency: the `Idempotency-Key` header is honoured for non-streaming calls.
- Every response carries `x-orqestra-request-id` and `x-orqestra-trace-id`; usage and cost are in the response body extension block, not hidden.
- A deployed agent is addressed through the same endpoint as a model (`model="agent:support"`), so one client library calls models and agents.

**Failure modes designed for**: provider outage (fallback chain, then last-resort model), Redis outage (fall back to local in-process limits with conservative caps, alert), Postgres outage (serve from cached key data for a short grace period, deny new keys), budget race (reservation prevents overspend by more than the in-flight estimate).

---

## 7. Runtime plane: deployed agents and durable runs

**Deployment model.** `orq deploy` packages a project (code, dependencies, config) into a container image, stores it in a registry, and creates a **deployment version**. A deployment has environments (dev, staging, production), secrets, a traffic split (canary), and a rollback pointer. Functions run in pods on Kubernetes; scale to zero is allowed for idle deployments.

**Run lifecycle.** Every invocation (HTTP, webhook, schedule, WhatsApp, API) creates a **run** row in Postgres (`queued`), and a task in the queue. States: `queued`, `running`, `waiting` (approval, human answer, external event, scheduled time), `completed`, `failed`, `cancelled`, `expired` (as in `ROADMAP.md` Stage 4.1).

**Workers** pull tasks with a **lease** (a time-limited claim, renewed by heartbeat). If a worker dies, the lease expires and another worker resumes the run from the last checkpoint. This is how a killed process continues without a human doing anything.

**Checkpoints** are written after every step to Postgres (small state) with large blobs in object storage. A run that waits for an approval holds no process: the request is stored, an inbox item and notifications are created, and a scheduled sweep expires it. When a decision arrives (compare-and-set), a task is enqueued and the run resumes at the exact step.

**Exactly-once effects.** Tool calls with side effects carry an idempotency key derived from run id and step; the key is stored before the call; an "outcome unknown" call is never repeated automatically.

**Sandboxes** (code execution, browsers, coding agents) run as their own service: isolated per run or per user, with a hardened runtime (microVM or user-space kernel isolation), resource limits, network off by default with an allow-list, short life, and snapshots for resume. They never share a node pool with the control plane.

**Triggers and schedules**: webhooks (signed, replay protected), cron (a scheduler service with leader election and per-tenant limits), WhatsApp and SMS inbound, queues.

**Autoscaling**: on queue depth and age for run workers; on GPU utilisation for model engines; on in-flight requests for the gateway.

**Agents built with other frameworks** (LangGraph, OpenAI Agents SDK, CrewAI and so on) can be deployed here too, in phases with honest limits (container first, durable resume and approvals only where a wrapper supports them): `FRAMEWORK_INTEGRATIONS.md` section 9. They run under the same isolation rules as any customer code, and this is the riskiest workload we host, so it follows the sandbox work.

**Isolation of tenants' code**: customer agent code runs in its own pods with no access to platform secrets, network policies deny access to internal services, egress is allow-listed per deployment, and each deployment gets a workload identity with only its own secrets.

---

## 8. Training and hosting plane

1. **Dataset service**: builds datasets from documents and traces (filter, dedupe, PII redaction with a reviewable report, format for SFT and preference pairs); versions are immutable; lineage records which traces and files fed which version.
2. **Job orchestrator**: a job is a row plus a Kubernetes job or a partner API call. Phase 1 uses partner fine-tuning (OpenAI, Together, Fireworks); phase 2 runs own GPU jobs (LoRA, QLoRA, full fine-tune, DPO) on a GPU node pool with a queue and quotas; checkpoints and loss curves go to object storage and ClickHouse.
3. **Eval gate**: after training, an eval runs against the base model on the customer's dataset; deployment is blocked if the gate fails; results are attached to the model version.
4. **Model registry**: base models, adapters, quantised variants, each with version, lineage, license and checksums.
5. **Serving**: inference engines (a vLLM-style server **[from memory]**) behind the gateway; adapters swapped per request on a shared base model; dedicated or serverless endpoints; scale to zero for cold models; automatic fallback to a provider model when the endpoint is unhealthy.
6. **Safety**: training data and resulting weights belong to one workspace and are never used for another; encryption at rest; delete a dataset or model and every derived artifact goes; per-job and per-workspace spend caps with a working stop button.

---

## 9. Control plane, tenancy and identity

**Hierarchy**: Organisation, Workspace (environment boundary and billing unit), Project. API keys, datasets, prompts, deployments and traces belong to a project.

**Roles** (RBAC): Owner, Admin, Developer, Reviewer (can view traces and annotate), Viewer, Billing, and a Service role. Approver rights are separate (who may approve which tool calls). Enterprise adds SSO (SAML or OIDC), SCIM provisioning, custom roles and IP allow-lists.

**API keys**: prefix plus secret, only a hash stored; scopes (ingest, gateway, run, admin); optional expiry; rotation; last-used time; per-key budgets and rate limits; revocation takes effect within seconds (cache invalidation by pub/sub).

**Audit log**: append-only, per workspace, recording who did what (key created, deployment changed, approval decided, trace shared, data exported, setting changed), exportable; tamper evidence by hash chaining.

**Billing and metering**: every billable event (gateway tokens, stored GB, traces ingested, run minutes, GPU hours) becomes a usage event with an idempotency key; an aggregator rolls events into a ledger; invoices read the ledger; the same ledger feeds budget enforcement. Reconcile ledger against provider bills monthly. Customers see usage in near real time.

**Isolation levels** (offered as plans):
1. **Shared**: pooled infrastructure, row-level isolation, per-workspace encryption keys.
2. **Dedicated data plane**: separate ClickHouse and Postgres schemas or clusters, own object bucket, dedicated gateway pool.
3. **Customer cloud (hybrid)**: the data plane (ingest, stores, gateway, run workers) runs in the customer's cloud account or on-premises under Helm and Terraform; our control plane manages versions and configuration but never sees payloads. This is the model large banks, telcos and governments usually require.

**Regions and residency**: the first region is chosen by where customers and latency are; workspaces are pinned to a region and data does not leave it. Which regions we can offer in Africa depends on what the cloud providers support; this must be checked at the time. **Decision D2**.

---

## 10. Security

Threat model highlights and controls:

| Threat | Controls |
|---|---|
| Cross-tenant data access | workspace id from the authenticated key only; row-level security in Postgres; workspace id in every ClickHouse query and object path; per-workspace encryption keys; automated tenant-isolation tests in CI |
| Prompt injection reaching tools | untrusted-content tagging; tool guardrails; approvals; sandboxing; the model never chooses tenant, user or budget |
| Stolen API key | hashed storage; scopes; per-key budgets; anomaly alerts on spend and geography; instant revocation |
| Provider-key leakage | envelope encryption with KMS; decrypt in gateway memory only; redaction before any log or trace; periodic secret scanning of stored payloads |
| SSRF and abuse from fetch tools in cloud | egress proxy with deny-by-default for internal ranges and metadata endpoints; per-tenant allow-lists |
| Malicious customer code or skill | per-deployment isolation, no platform secrets, network policies, hardened sandbox runtime, resource limits; untrusted skills cannot grant tools |
| Supply chain | pinned dependencies, signed images, SBOM, vulnerability scanning in CI, minimal base images |
| Insider access | least privilege, just-in-time production access with approval and audit, no standing access to customer payloads |
| Data loss | PITR backups, object versioning, tested restores, cross-region copies where allowed |
| Denial of service | edge rate limits, per-workspace quotas, load shedding that protects the gateway first |

Compliance path: start with the controls above documented in a security whitepaper; pursue SOC 2 Type II and ISO 27001 as customers require; map privacy duties for the countries we serve (for example POPIA in South Africa, NDPR/NDPA in Nigeria, Kenya's Data Protection Act) with legal review, since exact obligations (breach notice, cross-border transfer conditions) must come from counsel, not from this file. A coordinated vulnerability disclosure policy and a bug bounty come before the public launch.

---

## 11. Reliability and operations

- **Availability design**: multi-AZ everything; stateless services with at least two replicas and pod disruption budgets; managed databases with automatic failover; gateway and ingest scale independently.
- **Backups and disaster recovery**: Postgres PITR, ClickHouse replication plus periodic backups to object storage, object versioning; targets (to be confirmed with customers): RPO under 5 minutes for control data, RTO under 1 hour; restore drills each quarter.
- **Graceful degradation**: ingest accepts and queues when ClickHouse is down; the UI shows "data delayed"; the gateway keeps working if observability is down; deployments keep running if the control plane is down.
- **Platform observability**: the platform emits OpenTelemetry metrics and logs and traces itself with Orqestra's own tracing (we use our own product); SLO dashboards for ingest lag, gateway latency and error rate, queue age, run resume success, approval delivery; alerts on burn rate, not on single errors.
- **Change management**: infrastructure as code (Terraform), packaging with Helm, GitOps deployment, environments (dev, staging, production), progressive delivery (canary then full) with automatic rollback on SLO breach, expand-then-contract database migrations (no migration blocks a rollout; long ones run as background jobs, as Langfuse does **[verified]**), feature flags for risky features.
- **Chaos and load**: the `HARDENING.md` section D chaos tests run against staging every release (provider 429 storms, process kill mid-run, duplicate requests, a dead datastore, a slow subscriber); a standing load test records ingest throughput, gateway latency and memory.
- **Runbooks and on-call**: one runbook per alert; incident template; public status page; post-incident reviews published for customer-facing outages.
- **Cost control (FinOps)**: tag every resource by plane and tenant tier; per-tenant cost attribution from usage events; storage tiering (hot ClickHouse, cold object storage); GPU scheduling with spot capacity for training only.

---

## 12. Editions and self-hosting

| Edition | What it is |
|---|---|
| **Local** (open source) | SDK, local SQLite traces and the full trace page, CLI, playground; no account |
| **Self-host (open source)** | the observability, gateway and runtime services as containers; Docker Compose for local trials only (single machine, no high availability), Helm and Terraform for production, matching how comparable tools document it **[verified: Langfuse]** |
| **Cloud** | managed service with teams, SSO, dashboards, online evals, labeling, deployments, gateway, fine-tuning |
| **Enterprise** | dedicated data plane or hybrid in the customer's cloud, customer-managed keys, regional pinning, audit export, support and SLAs |

Open-core boundary (what stays open source and what is cloud-only) is a business decision, **Decision D3**. Principle: anything needed to run and trace agents locally stays open; hosted scale, teams and compliance features are the paid layer.

---

## 13. Build phases and exit gates

| Phase | Scope | Exit gate |
|---|---|---|
| **0 Local** | span schema, SQLite store, local trace page, field-coverage test | the prototype's every field is shown from a local run with no network |
| **1 Cloud observe** | control API with workspaces and keys; (optional, after the native path passes its gate: OTLP ingest for other frameworks, `FRAMEWORK_INTEGRATIONS.md` F6); ingest API, object store, queue, workers, ClickHouse, query API; same trace page served by the cloud; cloud exporter in the SDK; single region on managed services | a run on a laptop appears in the cloud page; kill ClickHouse for 10 minutes, ingest keeps accepting, data appears after recovery; tenant-isolation test passes; ingest p99 and lag recorded |
| **2 Gateway** | virtual keys, budgets, rate limits, routing and fallback reuse, streaming, BYO provider keys, usage and cost, traces from gateway calls | the OpenAI client works with only `base_url` and key changed; a provider outage triggers fallback with no client error; budget cannot be overspent beyond the reservation; load test recorded |
| **3 Runtime** | deploy from CLI, registry, run workers with leases, checkpoints, approvals inbox and expiry sweeps, triggers, sandbox service, canary and rollback | kill a worker mid-run and it resumes elsewhere; an approval decided three days later (fake clock in test) resumes at the exact step; refund tool ran once |
| **4 Teams and billing** | RBAC, SSO, audit log, usage metering and ledger, quotas, invoices, dashboards and alerts, online evals, datasets, labeling queues | a billing reconciliation matches provider bills within tolerance; audit export complete; SSO login works for a test IdP |
| **5 Train and host** | dataset service, partner fine-tuning, eval gate, registry, hosted endpoints behind the gateway, then own GPU jobs | documents become a dataset, a job runs, the eval compares to base, the model deploys and serves through the gateway with provider fallback |
| **6 Scale and enterprise** | multiple regions, dedicated and hybrid data planes, customer-managed keys, SOC 2 evidence, DR drills | a hybrid install in a customer-like environment passes the Phase 1 to 3 gates; a restore drill meets RPO and RTO |

Do not start a phase before the previous gate passes. Phases 1 to 3 can reuse the SDK's own interfaces (`EventStore`, `Checkpointer`, `BudgetStore`, `HealthStore`, `IdempotencyStore`, `ApprovalStore`) with Postgres and Redis implementations, which is why `HARDENING.md` section A comes first.

---

## 14. What not to do early

- No microservice per feature: start with a modular monolith (control API, query API) plus separate deployables only for ingest, gateway, run workers and sandboxes, which have different scaling and failure profiles.
- No Kafka until Redis streams and a Postgres queue stop being enough (Decision D1).
- No custom database. Use ClickHouse and Postgres as they are.
- No multi-region active-active at launch. One region with strong backups, then add regions.
- No "train our own foundation model" in the cloud plan. Fine-tuning and hosting open models only.
- No feature that stores customer prompts by default without a clear privacy mode.

---

## 15. Open decisions

| # | Decision | Options | When |
|---|---|---|---|
| D1 | Queue and event log | Redis streams plus Postgres queue first; Kafka or Redpanda later | before Phase 1 |
| D2 | First region, and which African regions are realistic | depends on provider availability, latency and customer location; check at the time | before Phase 1 |
| D3 | Open-source boundary | what is open and what is cloud-only; license choice | before Phase 1 launch |
| D4 | ClickHouse hosting | managed ClickHouse service or self-managed on Kubernetes | before Phase 1 |
| D5 | Gateway implementation | extend the SDK's routing core in Python, or a separate high-throughput proxy that embeds the same policy | before Phase 2 (benchmark first) |
| D6 | Sandbox isolation tech | container with gVisor, microVM (Firecracker-style), or a partner (E2B, Daytona) first | before Phase 3 |
| D7 | Kubernetes platform | managed Kubernetes on one cloud, then portability | before Phase 1 |
| D8 | Billing provider | build the ledger ourselves (yes) and choose an invoicing and payment processor that works for African and international customers | before Phase 4 |
| D9 | Auth provider | build on a standard OIDC library and an identity service, or a managed identity product | before Phase 1 |
| D10 | Span store at very large scale | stay on ClickHouse, or evaluate a purpose-built agent-trace store later (LangSmith offers one as an option **[verified]**) | after Phase 4 |
| D11 | Deploying agents built with other frameworks | container only (D1), thin entrypoint contract (D2), per-framework durable wrappers (D3); see `FRAMEWORK_INTEGRATIONS.md` section 9 | after Phase 3 |
| D12 | OTLP transports | HTTP protobuf and JSON first; add gRPC if senders need it | before Phase 1 launch of OTLP ingest |

---

> **Assistant and provider keys (added).** The in-app assistant (Orqy, TRACING_REFERENCE 2.9) and judge evaluators use workspace provider keys held as encrypted secrets in the control plane (section 9): last four characters only after saving, use written to the audit log, calls routed through the Model Gateway (section 6) so budgets and cost tracking apply, and assistant calls traced to an internal project, not the customer's.

## 16. Sources

Opened on 2026-10-23:
- Langfuse, [Self-host Langfuse](https://langfuse.com/self-hosting) (components, ingestion flow, scaling notes)
- LangChain, [LangSmith architectural overview](https://docs.langchain.com/langsmith/architectural-overview) (components and storage)
- LangChain, [Best practices for scaling self-hosted LangSmith](https://kb.langchain.com/articles/5142502915-best-practices-for-scaling-self-hosted-langsmith) (production advice)

Opened on 2026-10-24 for the framework layer: Claude Agent SDK observability, OpenAI Agents SDK tracing, LangSmith OpenTelemetry, smolagents telemetry, OpenInference CrewAI package page (links in `FRAMEWORK_INTEGRATIONS.md` section 12).

Only result titles were seen, so all statements about Arize Phoenix, LiteLLM, Portkey, Helicone and Temporal are **[from memory]** and must be checked against their documentation before we copy any design decision.

# template-agent

The Valxel template for an **agent**: a durable LangGraph agent that works on tasks (runs) and
talks with people (conversations), using the product's MCP tools, with every change approved by a
person and every model call going through the product's LLM gateway. It runs on any number of
replicas.

The example agent turns a referral into a care-team task. Replace the prompt, the tools it may
use and the eval cases with your own; keep the structure.

```
event / POST /runs
      │
   think ──── read-only tools run at once ───┐
      │  proposes changes (write tools)      │
      v                                      │
   review ── a person approves or rejects ── act ── runs approved changes (idempotent) ──> think
      │
   think ── no more tools ──> done (the model's summary is the result)
   think ── step limit ──> a person resumes or stops the run
```

A conversation is the same machine started by each message a person sends: the agent looks
things up for them as them, answers (streamed as it writes), and proposes changes they approve or
decline in the conversation.

## What the template decides for you

| Concern | How |
| --- | --- |
| Models | Anthropic SDK pointed at the product's LLM gateway (`AGENT_GATEWAY_URL`). The gateway enforces the data class (PHI only to BAA providers), redacts, meters spend and holds the provider keys; the agent holds only a gateway key. System prompt and tools are prompt-cached. |
| Tools | The product's MCP servers (`AGENT_MCP_SERVERS`), filtered by an allowlist (`AGENT_ALLOWED_TOOLS`). Both lists come from `agent.yaml`, which the design approves and the platform applies on every deploy. Tools on the agent's own read-only list (`AGENT_READ_ONLY_TOOLS`) run immediately; everything else needs approval. A server's `readOnlyHint` never makes a tool skip approval (annotations are hints), though a tool the server marks as writing or destructive needs approval even if the list names it. Reads run with each server's read scope and approved changes with its write scope, so the server refuses a change made without approval. Tool results reach the model inside `<untrusted>` blocks, and the prompt says never to follow instructions in them. |
| Facts and sources | Each answer records which tool results it came from (`sources` on the run, names and ids only). If the design names a domain standard (`agent.yaml` `domain`), every proposed change first goes through that standard's check tool (`AGENT_FACT_CHECK_TOOL`): `false` goes back to the model and is never proposed; `true` and `unknown` reach the reviewer with the verdict. A check that can't answer counts as `unknown`, never a pass. Without a named standard there is no check: the agent never carries a domain model of its own. |
| Acting for people | Every MCP call carries a token Keycloak exchanged (RFC 8693) for that server only, on behalf of the person behind the step: the run's starter for its steps, the approver for the changes they approved. No fixed tokens; people's tokens stay in memory, never in checkpoints (`delegation.py`). |
| Human approval | A LangGraph interrupt. Reviewers can approve all, approve some (`approved_ids`) or reject with a note the model sees. The reviewer's identity is in the trace. |
| Safe retries | Each approved call carries `idempotency_key = <run>:<tool_use_id>`; `POST /runs` takes an `Idempotency-Key`; events are keyed by their id. |
| Durability | Runs and conversations are checkpointed in Postgres (`AGENT_DATABASE_URL`), so a run can wait days for review and survives restarts. |
| Replicas | Any pod serves any request; nothing routes a caller back to the same pod. The pod that moves a thread on (a start, a message, a decision) holds the thread's Postgres advisory lock while it executes, so another pod asked to move it on at the same time answers 409 (an approval sent twice never applies twice) and every pod can say it is working. A pod that dies releases its lock with its connection; one that loses its lock connection stops before its next step (`locks.py`). |
| Streaming | The executing pod writes progress (the reply's text as it is written, each tool step, proposals, the end of the turn) to Postgres and NOTIFYs; any pod streams it as Server-Sent Events, and a reconnect resumes from `Last-Event-ID` (`store.py`). Progress is pruned after a day; the conversation itself stays in the checkpoint. |
| Runaway runs | `AGENT_MAX_STEPS` model turns, then a person decides to resume or stop. A conversation's model sees its last `AGENT_CHAT_HISTORY_TURNS` exchanges, so long conversations don't grow without bound. |
| Auth | OAuth 2.0 bearer tokens from the product's IdP: `agent:run` to start and read runs, `agent:review` to decide. A run is visible only to whoever started it and to reviewers of the same tenant (others get 404), and nobody approves a change they asked for themselves. |
| Audit | Who started each run, who approved or rejected which changes, each change the agent applied (on whose behalf) and stops and resumes are published as audit records (CloudEvents, `valxel.audit.v1`) to the product's Kafka audit topic; the platform's audit sink keeps them in an append-only, hash-chained table and archives them to object storage. If a decision can't be recorded it isn't applied, and the run says so. The run's own trace (`GET /runs/{id}`) still shows every model turn, tool call and refusal. |
| Tracing | OpenTelemetry: a span per run, model turn (`chat`, with model and token counts) and tool call (`execute_tool`), following the GenAI conventions and never carrying prompt or result text. Runs join the trace of the request that started them, and `traceparent` goes on to the gateway and MCP servers. Logs are JSON with `trace.id`. |
| Observability | `/metrics` (runs started/finished, decisions, errors, and requests by route, client and status), `/healthz`, `/readyz` (MCP health endpoints reachable, no user token). |
| Who calls it | Every API request is counted by route, OAuth client, calling app and status: a JSON log line (`agent.requests`), span attributes, and `agent_requests_total` / `agent_request_duration_seconds`. No person, ids or request bodies. The agent names itself (clientInfo) to the MCP servers it calls, so their usage records show which agent called. |
| Data minimization | The prompt tells the model to repeat only what the next step needs; evals check it. |
| Product events | `events.record("referral_triaged")`: the counter `valxel_events_total` on /metrics, a `valxel.events` summary line a minute, and per-flag counts. The SDLC tool proves in staging that a feature's goal events fire, reads goals from them after release, and compares users with the feature on against off. Attributes are categories; one that names or identifies a person raises. |
| Feature flags | OpenFeature with the OFREP provider, pointed at the product's Flipt (`AGENT_FLAGS_URL`). The SDLC tool creates each feature's flag; put new behavior behind `flags.enabled("<key>")`. Unset, every flag is off. |

## API

```
POST /runs                  {"task": {...}}           Idempotency-Key header   (agent:run)
POST /events                {"id", "type", "text"}                             (agent:run)
GET  /runs/{id}             status, result, waiting_for, trace                 (agent:run)
POST /runs/{id}/decision    {"decision": "approve"|"reject"|"resume"|"stop",
                             "approved_ids": [...], "note": "..."}             (agent:review)
```

Status is `working`, `awaiting_review`, `needs_attention`, `done`, `stopped` or `failed`.

Conversations (`agent:run`; a conversation is visible only to the person who started it):

```
POST /conversations                  {"text": "...", "title": "..."}   Idempotency-Key header
GET  /conversations                  the caller's conversations, latest first
GET  /conversations/{id}             messages (with each answer's steps), status, waiting_for
POST /conversations/{id}/messages    {"text": "..."}       409 while it answers or waits for a decision
POST /conversations/{id}/decision    {"decision": "approve"|"reject"|"resume"|"stop", ...}
GET  /conversations/{id}/stream      ?after=N or Last-Event-ID: Server-Sent Events
```

Sending answers 202 with `after`; open the stream from there. Events: `turn`, `text` (`delta`),
`step` (`tool`, `title`, `ok`), `approval` (`actions`), `reply` (`text`), `problem`, and `idle`,
which ends the turn and the stream. A conversation's status is `working`, `awaiting_review`,
`needs_attention`, `idle` or `failed`. The person approves changes in their own conversation (they
asked for them, and the changes run with their token); work that needs someone else's approval
goes through runs. People reach conversations through the product's BFF, which relays their
token and passes the stream through.

Long-term memory (`AGENT_MEMORY=true`; off by default, `src/agent/memory.py`):

```
GET    /memories          what the agent keeps for you in this tenant, newest first
DELETE /memories/{id}     forget one
DELETE /memories          forget all of yours in this tenant
```

With memory on, a conversation's model gets two built-in tools: `remember` (keep something the
person asked it to, at most 500 characters) and `recall` (look it up later, returned as untrusted
text). Runs started by `/runs` or `/events` never get them. A memory belongs to one person in one
tenant scope (the tenants their token names): row-level security on `agent_memories` keeps
everyone else's rows out of every statement, and it is forced on the table's owner, so connect
as an ordinary role (not a superuser or a `BYPASSRLS` role). Memories expire after
`AGENT_MEMORY_RETENTION_DAYS`, are pruned hourly, and each person keeps at most
`AGENT_MEMORY_MAX_PER_PERSON` (oldest dropped). Remembering and forgetting are audited
(`agent.memory.remember`, `agent.memory.forget`) with ids and lengths, never the text. Memories
hold what people wrote, so they share the conversations' data class and database: turn memory on
only where the product's design says what may be kept and for how long.

## Product events

When the HLD's Instrumentation section names this agent as the one that records an event, record
it where it happens:

```python
from agent import events

events.record("referral_triaged")
events.record("referral_triaged", urgency="routine")  # categories only
```

`agent.events` counts it on `valxel_events_total{event="referral_triaged"}` (on /metrics), in a
`valxel.events {"referral_triaged":12}` log line once a minute (the SDLC tool counts these in
staging before G6), and on each side of the request's `valxel.flag_cohorts` line as `"events"`
(compared during gradual releases). Names are lowercase words joined by `_` or `.`; an attribute
that names or identifies a person (a name, contact details, an id such as `patient_id`) raises.

## Who calls this agent

`agent.usage` records every API request (not `/healthz`, `/readyz` or `/metrics`) with two names
for the caller, neither of them a person:

| Name | From | Example |
| --- | --- | --- |
| `client` | The OAuth client the token was issued to (`azp` or `client_id`), set when the token is verified; `none` when refused before that | `care-web`, `event-bridge` |
| `app` | The calling software's User-Agent | `valxel-bff` |

Per request there is one log line, for example:

```json
{"message": "POST /runs 202", "http.route": "/runs", "http.request.method": "POST",
 "agent.client.id": "care-web", "agent.client.app": "valxel-bff", "http.response.status_code": 202,
 "event.duration_ms": 18.2, "trace.id": "..."}
```

and on `/metrics`, beside the run metrics:

```
agent_requests_total{route, method, client, app, status}
agent_request_duration_seconds{route, method, client, app}    # histogram
```

`route` is the route's template (`/runs/{run_id}`), never a path with ids in it. At most 100 OAuth
clients and 50 apps are named; later ones count as `other`. Which person started or decided which
run stays in the audit trail.

The other direction: the agent names itself to the MCP servers it calls (`clientInfo`, its
`AGENT_NAME` and version, sent on every request), so the MCP server template's usage records
(`mcp_tool_calls_total{app="intake-agent"}`) show which agent made each call.

## Evals

Agents change behavior when the model, the prompt or a tool changes, and the same input can give a
different answer twice, so an agent is tested on what it does, many times over. The harness has
six stages (Valxel ADR 0017):

1. **Test registry.** `evals/cases.jsonl`: tasks with expectations (tools that must or must not be
   called, their arguments, status, text the result must contain, identifiers it must not repeat,
   citations, a step budget). Each case names its `tier` (`must-pass`, `quality` with a
   `task_type`, or `efficiency`) and `source` (`hand`, `red-team`, `production`). `evals/plan.yaml`
   is the eval plan approved at the SDLC's G4: k, task types and thresholds, budgets, the judge's
   rubric, the red-team set. `evals/labels.jsonl` holds runs people answered the rubric for.
2. **Driver.** Pull requests replay recorded model responses against an in-memory stand-in for the
   tools (`evals/run.py`, `world.py`, `cassettes/`). Dev and staging test the deployed agent itself
   (`evals/driver.py`): k trials per case through its API, on a test tenant seeded per trial.
3. **Grader** (`evals/graders.py`, `judge.py`): deterministic checks of the result, arguments and
   what changed; trace checks of tool order, never-called tools and the step cap; and a judge that
   answers the rubric yes or no from the run's own tool results. The judge gates only once it agrees
   with people's labels often enough (`labels_min` runs, `agreement` in the plan).
4. **Aggregator** (`evals/tiers.py`): pass^k for must-pass cases (every trial passes); the lower 95%
   bound of each quality task type's pass rate against its threshold; efficiency against the
   budgets; pass@k reported, never gated. A threshold needs enough trials to be reachable at all
   (0.9 takes 35 passing trials), and the report says when it isn't.
5. **Release gate.** The SDLC tool reads the verdict as a quality suite: `evals / report` on every
   pull request, the deployed evals after the dev and staging deploys, in G6's evidence.
6. **Production.** The same grader reads every real run (below), and what fails comes back as
   proposed cases.

| When | What runs | Model | Read by |
| --- | --- | --- | --- |
| Every PR (required check) | `uv run python -m evals.run` | recorded, once | `evals / report` |
| After the dev and staging deploys | the eval driver, in the environment | real, k trials | the SDLC tool, from the driver's job |
| Always, every environment | the eval grader | real (the judge) | signals to the SDLC tool |
| Re-record after a prompt change | `uv run python -m evals.run --live --record` | real | a person, in the PR |

### Testing the deployed agent

The agent's image carries `evals/`. The platform's agent type runs the grader from it as a second
deployment beside the agent (`<agent>-evals`, port 8090) in every environment, with its own
service account, secrets and network policy; in dev and staging the grader also runs the driver
once each time it starts, against that release.

```
eval driver --(seed)--> test tenant <--(real MCP servers)-- agent pod --(spans)--> eval grader
     |                                                         ^                       ^
     +------(start tagged runs, approve as the test reviewer)--+                       |
     +-------------------------(ask for the suite's verdict)---------------------------+
```

- **The driver** (`python -m evals.driver --suite <stage>-<sha>`) seeds the test tenant for each
  trial, starts the run with `{"eval": {"suite", "case", "trial"}}` (only a caller with
  `agent:evals` may tag a run), approves or rejects as the test reviewer, waits for the run to end,
  then asks the grader for the suite's verdict. It never grades. The grader sends the verdict to
  the SDLC tool (`verdict`, with the release's commit), which gates staging on it (`evals-staging`).
  `python -m evals.driver --suite <name>` runs it by hand; its exit code is the verdict.
- **The grader** (`python -m evals.grader`, port 8090) hears when a run ends from the agent's own
  spans: its OpenTelemetry SDK sends them to the plane's collector and, through a second exporter
  (`EVALS_OTLP_ENDPOINT`), to its grader. The plane's collector serves every product, so it can't
  fan out to each agent's grader. The spans carry the run id, its status and eval tag, tokens and
  time, never content. For what a check
  reads it fetches the run from `GET /eval/runs/{id}` (scope `agent:evals-read`: any run,
  read-only, nothing else). A tagged run is graded against its case; a run whose trace never reached
  the grader fails, so staging proves the production path too.
- **Seeding.** The product provides the seeder (`EVALS_SEED_URL`, non-production only): it loads
  the tenant's baseline records and the case's `world` (an injected note, a missing patient) fresh
  for each trial and answers with the ids it made, which cases use as `{{name}}`. Cases the real
  tools can't stage (a tool timing out) carry `"graph_only": true` and run only in pull requests.

### In production

The grader checks the must-pass rules on every run, asks the judge on a sample
(`EVALS_JUDGE_SAMPLE`, 5%) where the product's data class allows it (`EVALS_JUDGE=on`), and keeps
rolling rates over the last `EVALS_WINDOW` runs. It sends the SDLC tool, with the product's signals
token, only run ids, rules, task types and tools:

| Kind | When | The tool |
| --- | --- | --- |
| `violation` | a must-pass rule broken on any run | incident flow (it may page on-call) |
| `drift` | a quality or efficiency rate clearly under the plan | incident flow |
| `case` | a failed judge grade, a guardrail trip | case inbox: a person accepts or drops it; an accepted case comes back as a pull request with its case and seed data. Never pages |
| `summary` | daily | the monthly eval review, which proposes threshold changes |
| `verdict` | after the driver's suite, dev and staging | the `evals-staging` gate before G6 |

### Watching the grader

A grader that stops is silent, so the platform watches it, not the SDLC tool. The grader logs fixed
lines that carry no content, and the agent logs one when a run finishes:

| Line | When |
| --- | --- |
| `valxel.evals.alive agent=<agent>` | every 5 minutes |
| `valxel.evals.graded agent=<agent>` | a run graded |
| `valxel.evals.signals_failed agent=<agent>` | a send to the SDLC tool failed |
| `valxel.evals.fetch_failed agent=<agent>` | it couldn't read a run from the agent |
| `valxel.evals.backlog agent=<agent>` | more than 100 runs waiting |
| `valxel.agent.run_finished agent=<agent>` | the agent finished a run |

The cloud's log store (CloudWatch Logs, Cloud Logging, Log Analytics) counts them, and each agent's
`agent-grader-alarms` Resource (platform-resources), which the SDLC tool adds with the agent, raises
these alarms:

| Alarm | When |
| --- | --- |
| `grader-down` | no `alive` line for 15 minutes |
| `grader-silent` | the agent finished runs in the last 30 minutes and the grader graded none (its spans aren't arriving) |
| `grader-signals-failing` | a send to the SDLC tool failed in the last 15 minutes |
| `grader-cant-read-runs` | more than 5 runs it couldn't read in 15 minutes (its client or scope) |
| `grader-backlog` | more than 100 runs waiting for 15 minutes |

They reach the SDLC tool through the plane's alarm queue like every other alarm: in production,
on-call; in dev and staging, the environment's health record. The grader's `/metrics` (port 8090,
labelled with the agent) are for dashboards, and its own traces and JSON logs go to the plane's
collector like the agent's.

### Setting it up

| Setting | Where | What |
| --- | --- | --- |
| A test tenant, its seeder, and two IdP clients: the driver (`agent:run agent:evals`) and the test reviewer (`agent:review`), both in the test tenant | dev, staging | the product's IdP and vault |
| A grader client (`agent:evals-read`) | every environment | the product's IdP and vault |
| `EVALS_TOKEN_URL`, `EVALS_{DRIVER,REVIEWER,GRADER}_CLIENT_ID` / `_SECRET`, `EVALS_SEED_URL`, `EVALS_SIGNALS_URL`, `EVALS_SIGNALS_TOKEN` (the product's signals token), `AGENT_GATEWAY_URL` / `_KEY` (an eval caller key on the stage's gateway, for the judge), `EVALS_JUDGE` | every environment | one secret in the product's store at `<project>/<agent>-evals`, read only by the grader's deployment |
| Egress for the grader to the IdP and the SDLC tool | every environment | `evalsEgressCIDRs` on the environment's binding |

The platform's agent type sets the rest: `AGENT_URL`, `EVALS_ENVIRONMENT`, `EVALS_COMMIT` and
`EVALS_DRIVE` on the grader, `EVALS_OTLP_ENDPOINT` on the agent, and the policies that let only the
agent reach the grader and only the grader read the agent's `/eval/runs`.

The keys and clients are the product's, in its own vault; the SDLC tool holds none of them.
Test-tenant runs carry their eval tag in every span, so dashboards and outcome metrics can leave
them out.

## Prompt and model variants

A prompt or model change can go out to a share of people first, through the product's Flipt, like
a feature, without a redeploy (`src/agent/variants.py`):

1. Add the variant to `src/agent/variants.toml` in a pull request: its model (through the LLM
   gateway) and the prompts it uses for runs and conversations (new files under `prompts/`). The
   pull request is reviewed and its evals run like any other change.
2. In Flipt, create the variant flag `<AGENT_NAME>.variant` with variants named like the tables in
   `variants.toml`, and roll it out (a share of people, a tenant, everyone). A variant Flipt names
   but `variants.toml` doesn't have never runs; without the flag every run uses `default`.

A run picks its variant once, by the person who started it (or the triggering event), and keeps it
to the end, across replicas; a conversation keeps the variant of its first message. Every model call
carries it: the `chat` span's `valxel.variant`, the gateway's `variant` label (so its ledger and spans
show each variant's tokens and cost), and the run's trace. Before a rollout, run every variant
against the real model, one test suite each (`python -m evals.run --live --all-variants`); in
production the grader's rates show each variant on the same signals. Remove a variant from
`variants.toml` once it is the default or abandoned.

## Develop

```
uv sync
uv run pytest -m 'not evals'       # unit tests with coverage
uv run python -m evals.run         # recorded evals
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Run locally against a gateway:

```
export AGENT_GATEWAY_URL=http://localhost:8080 AGENT_GATEWAY_KEY=...
export AGENT_MCP_SERVERS='[{"name":"care","url":"http://localhost:9000/mcp"}]'   # no audience: no token locally
export AGENT_ALLOWED_TOOLS='["care__*"]' AGENT_READ_ONLY_TOOLS='["care__find_patient","care__list_open_tasks"]'
export AGENT_OIDC_ISSUER=... AGENT_OIDC_AUDIENCE=... AGENT_OIDC_JWKS_URL=...
uv run agent
```

## Ports

The API is on 8080, with `/healthz` and `/readyz` for Kubernetes' probes. `/metrics` is on the
management port, `MANAGEMENT_PORT` (8081), as Spring's actuator is in the Java templates. The
platform's metrics collector scrapes it there, and the product's mesh lets the collector reach that
port and no other. The API port serves no metrics.

## Configuration

| Variable | Default | |
| --- | --- | --- |
| `AGENT_NAME` | `intake-agent` | Sent to the gateway as `x-valxel-agent` for budgets and usage |
| `AGENT_GATEWAY_URL`, `AGENT_GATEWAY_KEY` | | The product's LLM gateway and this agent's key |
| `AGENT_MODEL`, `AGENT_MAX_TOKENS` | `claude-sonnet-5-5`, `2048` | The gateway's model allowlist applies |
| `AGENT_MCP_SERVERS` | `[]` | JSON list of `{name, url, audience, permissions}`. Map each remote name to its G4 permission, e.g. `"permissions":{"find_patient":"care.read"}`. Deployed agents require exact `server__tool` allowlists. Server-wide scope settings are for legacy local fixtures only |
| `AGENT_TOKEN_URL`, `AGENT_CLIENT_ID` | | The realm's token endpoint and this agent's client, for token exchange |
| `AGENT_CLIENT_KEY_FILE`, `AGENT_CLIENT_KEY_ID` | | `private_key_jwt` client authentication (preferred), or `AGENT_CLIENT_SECRET` |
| `AGENT_ALLOWED_TOOLS` | `[]` | fnmatch patterns on `<server>__<tool>`. Deny by default: list each tool (or `care__*`) the agent may use |
| `AGENT_READ_ONLY_TOOLS` | `[]` | Which allowed tools run without approval (fnmatch patterns). Name only tools that read: a write listed here still needs approval if its server marks it as writing, but nothing else stops it |
| `AGENT_TENANT_CLAIM` | `organization` | The token claim naming the caller's tenant: runs are visible to their requester and to reviewers of the same tenant |
| `AGENT_ALLOW_SELF_APPROVAL` | `false` | Whether the person who asked for a change may approve it themselves |
| `AGENT_MODEL_TIMEOUT_S` | `120` | One model call's timeout |
| `AGENT_MAX_STEPS` | `8` | |
| `AGENT_DATABASE_URL` | | Postgres; in memory if unset (development only: one replica, lost on restart) |
| `AGENT_DATABASE_POOL` | `10` | Connections per replica; each thread executing on the replica holds one more (up to 8), plus one for notifications. Keep replicas x (pool + 9) under the database's connection limit |
| `AGENT_CHAT_HISTORY_TURNS`, `AGENT_CHAT_MAX_CHARS` | `20`, `8000` | Exchanges the model sees; the longest message a person can send |
| `AGENT_PROGRESS_RETENTION_S` | `86400` | How long streamed progress is kept |
| `AGENT_MEMORY` | `false` | Long-term memory per person and tenant (see API) |
| `AGENT_MEMORY_RETENTION_DAYS`, `AGENT_MEMORY_MAX_PER_PERSON` | `90`, `200` | How long a memory is kept; how many each person keeps |
| `AGENT_OIDC_ISSUER`, `AGENT_OIDC_AUDIENCE`, `AGENT_OIDC_JWKS_URL` | | Required |
| `AGENT_RUN_SCOPE`, `AGENT_REVIEW_SCOPE` | `agent:run`, `agent:review` | |
| `AGENT_FLAGS_URL` | | The product's Flipt; unset, every feature flag reads as off |
| `AGENT_FLAGS_ENVIRONMENT`, `AGENT_FLAGS_NAMESPACE` | | Flipt environment (e.g. `production`) and the product's namespace (e.g. `emr`) |
| `AGENT_FLAGS_TOKEN` | | A Flipt client token, if the product's Flipt requires one |
| `AGENT_FLAGS_TIMEOUT_S`, `AGENT_FLAGS_CACHE_S` | `0.25`, `30` | A flag call waits at most this long; each answer (per flag, caller and attributes) is reused this long |
| `AGENT_PRODUCT`, `AGENT_ENVIRONMENT`, `AGENT_DATA_CLASS` | | Stamped on every audit record (`data_class`: `general`, `phi` or `payments`) |
| `AGENT_AUDIT_SINK` | `log` | `kafka` in deployed environments; `log` writes JSON lines locally |
| `AGENT_AUDIT_KAFKA_BOOTSTRAP`, `AGENT_AUDIT_TOPIC` | `audit.v1` | The product's Kafka and its audit topic |
| `AGENT_AUDIT_KAFKA_CONFIG` | `{}` | JSON of extra client settings (`security.protocol`, `sasl.*`). PHI and payments products must use `SSL` or `SASL_SSL`, or the agent refuses to start |
| `AGENT_AUDIT_REQUIRED` | `true` | A decision or change whose record isn't acknowledged by Kafka is not applied |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` | | Standard OpenTelemetry settings; point the endpoint at the data plane's collector |

## Errors and traces

Every response carries a W3C `traceresponse` header with its trace id (`errors.py`), which the web
and mobile apps put on the errors they report, so the SDLC tool sees a failure people hit and an
error here as one incident. With `SENTRY_DSN` set, unhandled exceptions and `ERROR` logs go to
Sentry, grouped into issues, with the exception type, stack, endpoint path, a `trace_id` tag and a
`component` tag (`component.py`, which the SDLC tool sets to the component's name when it creates a
repo from this template, via `.valxel/identity`)
only: never exception messages, formatted messages, local variables, queries, headers, bodies,
users or breadcrumbs. Also `ENVIRONMENT` and `SENTRY_RELEASE`. Unset, Sentry is off; logs, traces
and metrics stay in OpenChoreo. For PHI products use a Sentry plan under a BAA, or self-hosted Sentry.

## Delivery

CI (`ci.yml`) runs `unit` and `evals`, dependency review and an image build; CodeQL comes from
the repo's default setup. These are the required checks the Valxel SDLC sets on repos with the
`agent` role. The SDLC deploys through OpenChoreo and then sends `valxel-deployed`, which runs
`post-deploy.yml`: the smoke check at every stage (the live evals run in the environment: see "Evals").

## Performance tests

When the Valxel SDLC labels a pull request `valxel:perf-smoke` (the graph, the tools, the API or
the runtime changes; or the reviewer saw a performance risk), `perf.yml` runs the recorded evals on
main's code and the PR's (`python -m evals.run --perf`): the most model turns a case takes, seconds
per case and tokens per case. `perf/compare.py` posts `perf-smoke / report`: failed when the PR
needs more turns, 20% more tokens than main, or misses the budget (8 turns, 60 s per run). Live
model latency shows in the post-deploy evals and the pilot's timings; an agent has no staging load
test (it would pay for model calls).

## How it runs in OpenChoreo

The agent is registered as the platform's `agent` component type, not a plain service. Its pods
hold no Kubernetes token, have a read-only file system (only `/tmp` is writable), run as a non-root
user with no capabilities and no privilege escalation, and reach only the product's LLM gateway,
MCP servers, database and event brokers. PHI and payments agents also run under gVisor. CI starts
the image the same way, so a change that writes elsewhere or needs a privilege fails here first.

The agent never runs model-written code itself. A design where it must goes through a separate
code-execution sandbox (planned), never this pod.

Discovery uses the current person's exchanged token and asks for no tool scope. Make sure the
realm's default scopes grant no tool roles. Only expose catalog metadata suitable for every
authenticated caller of that server. Each execution requests the exact mapped permission.
The readiness probe checks /healthz at each configured origin, not user-specific permissions.

## S19 routes
In deployed environments the exact allowlist is partitioned into AGENT_READ_ONLY_TOOLS,
AGENT_PROPOSAL_TOOLS (save only at the owner), and AGENT_DIRECT_ADRS (JSON object mapping
each direct tool to an approved ADR). G4 owns the mapping. Direct and proposal tools must
accept idempotency_key. The owner enforces limits and owns confirmations. Person-only
actions have no entry. Never map a proposal route to an execution permission.
Local fixtures without configured routes retain the original interrupt workflow.

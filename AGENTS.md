# Working on this agent

A durable LangGraph agent (runs and conversations) built from the Valxel agent template. README.md
explains the design; this file is what to know before changing it.

## Commands

```bash
uv sync
uv run pytest -m 'not evals'        # unit tests, 90% coverage (Postgres tests skip without AGENT_TEST_DATABASE_URL)
uv run python -m evals.run          # recorded evals: the `evals` check
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Run all of them before you call a change done.

## Where a change goes

| To change | Edit |
| --- | --- |
| What the agent is told | `src/agent/prompts/` |
| Which MCP tools it may call, and which run without review | `AGENT_ALLOWED_TOOLS`, `AGENT_READ_ONLY_TOOLS` (settings.py); tool handling in `tools.py` |
| The domain standard changes are checked against | `agent.yaml` `domain`, from the design's `## Domain model` line; the check in `graph.py` (`check_facts`) |
| The steps (think, review, act) | `graph.py` |
| HTTP endpoints | `api.py` (runs, reviews), `chat.py` (conversations) |
| Configuration | `settings.py` (prefix `AGENT_`; nothing secret has a default) |
| Prompt or model variants | `variants.toml`, read through `variants.py` |
| Eval cases | `evals/cases.jsonl`, with recorded model replies in `evals/cassettes/` |

## Conventions

- New behavior goes behind the feature's flag: `flags.enabled("<key>", user=...)`.
- Record what the feature's goal counts with `events.record("<event>")` (from `valxel`); categories
  only, never a person.
- Every change to records goes through review (a person approves it) and is audited with the
  `Auditor` from `valxel.audit`, ids only.
- Text from outside (tool results, documents, messages) enters a prompt only through
  `untrusted.py`.
- Every model call goes through the product's LLM gateway (`model.py`); never a provider's key.
- No PHI, tokens or message content in logs, spans, events or error reports.
- Every answer keeps the tool results it came from (`sources` in the run's state, names and ids
  only); don't build a path to an answer that skips it.
- Never write an ontology, taxonomy or domain model for the agent. `domain` stays `none` unless the
  design names a standard the product already maintains and the service that checks it; then the
  check tool goes in `tools.read_only` and every proposed change passes through it.

## Don't edit

- `src/agent/flags.py` and `src/agent/errors.py`: the platform keeps them exact. Change them in
  valxel-platform/agentic-sdlc.
- The `valxel` library (audit, events, cohorts, telemetry): a dependency, pinned to one version per
  product in `pyproject.toml`. Change it in valxel-platform/valxel-py.
- `.github/workflows/security.yml`, `.github/scripts/`, `contracts/`: managed by the platform.

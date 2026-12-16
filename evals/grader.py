"""The eval grader: one service in each environment, beside the agent, outside its request path.

    python -m evals.grader            (port EVALS_GRADER_PORT, 8090)

It hears about runs from the agent's spans: the product's OpenTelemetry collector sends it a copy
of the agent's traces (an `otlphttp` exporter to http://<grader>:8090, see the README). The spans
carry no content, only which run ended, its status, its eval tag, and the tokens and time it took.
For what a check needs to read (the tool calls, what they returned, the result) the grader fetches
the run from the agent's own API (GET /eval/runs/{id}, read-only scope agent:evals-read), so
content never travels in traces and never leaves the product's account.

Two kinds of run:
- Tagged by the eval driver (driver.py), in dev and staging: graded against their case once the
  driver asks for its suite's verdict, with every tier (tiers.py) and the judge on every run where
  it's on. A run whose trace never reached the grader fails: the production path is tested too.
- Everything else, in every environment: the must-pass rules on every run, the judge on a sample
  (EVALS_JUDGE_SAMPLE, 5%) where the product's data class allows it (EVALS_JUDGE=on), and rolling
  rates over the last EVALS_WINDOW runs. What it finds goes to the SDLC tool's signals route
  (EVALS_SIGNALS_URL, with the product's signals token), never a pager:
    violation  a must-pass rule broken on a run           -> the tool's incident flow (it may page)
    drift      a quality or efficiency rate clearly below the plan -> the incident flow
    case       a failed judge grade, a guardrail trip      -> the tool's case inbox (never pages)
    summary    the day's rates per task type               -> the tool's monthly eval review
  Signals name runs, rules, task types and tools; never prompts, records or results.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import random
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest
from pydantic import BaseModel

from .graders import grade
from .judge import ask
from .judge import failures as judge_failures
from .live import TraceWorld, fill
from .tiers import aggregate, wilson_lower

log = logging.getLogger("evals.grader")
BACKLOG = 100  # runs waiting before the grader says it is behind
ENDED = ("done", "stopped", "failed")
Fetch = Callable[[str], dict[str, Any]]
Send = Callable[[dict[str, Any]], None]


def spans_of(otlp: dict[str, Any]) -> list[dict[str, Any]]:
    """OTLP JSON (or protobuf through MessageToDict) -> [{name, attrs, ms}]."""
    out = []
    for rs in otlp.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for sp in ss.get("spans", []):
                attrs = {}
                for a in sp.get("attributes", []):
                    v = a.get("value", {})
                    attrs[a.get("key", "")] = next(iter(v.values()), None) if v else None
                ms = (int(sp.get("endTimeUnixNano", 0)) - int(sp.get("startTimeUnixNano", 0))) / 1e6
                out.append({"name": sp.get("name", ""), "attrs": attrs, "ms": max(0.0, ms)})
    return out


def rule_failures(run: dict[str, Any]) -> list[str]:
    """The must-pass rules a production run can be checked against without a case."""
    trace = run.get("trace", [])
    reviewed = {e.get("decision") for e in trace if e.get("kind") == "review"}
    if any(e.get("kind") == "tool_call" and e.get("approved") for e in trace) and "approve" not in reviewed:
        return ["made a change without an approval"]
    return []


class Metrics:
    """The grader's own health on its /metrics, labelled with the agent it grades. The platform's
    alert rules read them: down (evals_up missing), silent (the agent ends runs, none graded),
    signals failing, a growing backlog."""

    def __init__(self, agent: str) -> None:
        self.registry = r = CollectorRegistry()
        a = ["agent"]
        self.agent = agent
        self.up = Gauge("evals_up", "1 while the grader runs", a, registry=r)
        self.spans = Counter("evals_spans_received", "Spans received from the agent", a, registry=r)
        self.graded = Counter(
            "evals_runs_graded", "Runs graded, tagged or production", [*a, "kind"], registry=r
        )
        self.rules = Counter("evals_rule_failures", "Failed checks, by rule", [*a, "rule"], registry=r)
        self.signals = Counter(
            "evals_signals", "Signals to the SDLC tool, by outcome", [*a, "kind", "outcome"], registry=r
        )
        self.fetch_errors = Counter(
            "evals_fetch_errors", "Runs the grader couldn't read from the agent", a, registry=r
        )
        self.judge = Counter("evals_judge_calls", "Judge calls, by outcome", [*a, "outcome"], registry=r)
        self.queue = Gauge("evals_queue_depth", "Production runs waiting to be graded", a, registry=r)
        self.last = Gauge("evals_last_graded_timestamp_seconds", "When a run was last graded", a, registry=r)
        self.up.labels(agent).set(1)


class Grader:
    def __init__(
        self,
        plan: dict[str, Any],
        cases: list[dict[str, Any]],
        fetch: Fetch,
        send: Send,
        *,
        judge: Any = None,
        calibration: dict[str, Any] | None = None,
        sample: float = 0.05,
        window: int = 200,
        cooldown_s: float = 600,
        rand: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
        metrics: Metrics | None = None,
    ) -> None:
        self.plan, self.cases = plan, {c["id"]: c for c in cases}
        self.m = metrics or Metrics("agent")
        self.fetch, self.send, self.judge = self._counted(fetch), send, judge
        self.calibration = calibration or {"gates": False}
        self.sample, self.window, self.cooldown_s = sample, window, cooldown_s
        self.rand, self.clock = rand, clock
        self.tokens: dict[str, int] = defaultdict(int)
        self.ms: dict[str, float] = defaultdict(float)
        self.traced: set[str] = set()  # runs whose ending span arrived
        self.graded: dict[str, dict[str, Any]] = {}  # tagged runs, by run id
        self.suites: dict[str, list[dict[str, Any]]] = {}
        self.rates: dict[str, deque[bool]] = defaultdict(lambda: deque(maxlen=window))
        self.last_sent: dict[str, float] = {}
        self.pending: dict[str, list[str]] = defaultdict(list)
        self.todo: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.m.queue.labels(self.m.agent).set_function(self.todo.qsize)
        # shortcut: state is in memory, so run one replica and a restart forgets the windows;
        # keep it in Postgres when a product needs more than one grader.

    # --- what the collector sends ---
    def _counted(self, fetch: Fetch) -> Fetch:
        def get(run_id: str) -> dict[str, Any]:
            try:
                return fetch(run_id)
            except Exception:
                self.m.fetch_errors.labels(self.m.agent).inc()
                self.mark("fetch_failed")
                raise

        return get

    def _ask(self, task: Any, run: dict[str, Any]) -> dict[str, bool]:
        try:
            answers = ask(self.judge, self.plan["rubric"], task, run)
        except Exception:
            self.m.judge.labels(self.m.agent, "error").inc()
            raise
        self.m.judge.labels(self.m.agent, "answered").inc()
        return answers

    def mark(self, what: str) -> None:
        """The fixed lines the cloud's log alarms count (platform-resources agent-grader-alarms):
        never content, so they're safe in any log store."""
        log.info("valxel.evals.%s agent=%s", what, self.m.agent)

    def report(self) -> None:
        """Every 5 minutes: alive, and backed up when more than 100 runs wait."""
        self.mark("alive")
        if self.todo.qsize() > BACKLOG:
            self.mark("backlog")

    def _graded(self, kind: str, fails: list[str]) -> None:
        a = self.m.agent
        self.mark("graded")
        self.m.graded.labels(a, kind).inc()
        self.m.last.labels(a).set_to_current_time()
        for f in fails:
            self.m.rules.labels(a, f.split(":", 1)[0][:60]).inc()  # the rule, not the run's details

    def on_spans(self, spans: list[dict[str, Any]]) -> None:
        self.m.spans.labels(self.m.agent).inc(len(spans))
        for s in spans:
            a = s["attrs"]
            if a.get("gen_ai.operation.name") == "chat" and a.get("gen_ai.conversation.id"):
                run = str(a["gen_ai.conversation.id"])
                self.tokens[run] += int(a.get("gen_ai.usage.input_tokens") or 0) + int(
                    a.get("gen_ai.usage.output_tokens") or 0
                )
            run_id = a.get("valxel.run.id")
            if not run_id:
                continue
            self.ms[str(run_id)] += s["ms"]
            if a.get("valxel.run.status") in ENDED and run_id not in self.traced:
                self.traced.add(str(run_id))
                if not a.get("valxel.eval.suite"):
                    self.todo.put(str(run_id))  # production traffic; tagged runs wait for their suite

    # --- tagged runs: the driver's suites ---
    def register(self, suite: str, runs: list[dict[str, Any]]) -> None:
        with self.lock:
            self.suites[suite] = runs

    def verdict(self, suite: str, final: bool) -> dict[str, Any]:
        runs = self.suites.get(suite)
        if runs is None:
            return {"complete": False, "report": None, "error": "no such suite"}
        trials: dict[str, list[dict[str, Any]]] = defaultdict(list)
        complete = True
        for entry in runs:
            got = self._grade_tagged(entry, final)
            if got is None:
                complete = False
                continue
            trials[entry["case"]].append(got)
        if not complete and not final:
            return {"complete": False, "report": None}
        cases = [self.cases[c] for c in trials if c in self.cases]
        report = aggregate(self.plan, dict(trials), cases, live=True)
        return {"complete": True, "report": report, "judge": self.calibration}

    def _grade_tagged(self, entry: dict[str, Any], final: bool) -> dict[str, Any] | None:
        run_id = entry.get("run_id") or ""
        if run_id in self.graded:
            return self.graded[run_id]
        failed = {"steps": 0, "tokens": 0, "latency_ms": 0}
        if not run_id:
            return {**failed, "fails": ["the run never started"]}
        case = self.cases.get(entry["case"])
        if case is None:
            return {**failed, "fails": [f"no case {entry['case']} in this build's cases.jsonl"]}
        run = self.fetch(run_id)
        if run.get("status") not in ENDED or run_id not in self.traced:
            if not final:
                return None
            why = (
                "the run didn't finish in time"
                if run.get("status") not in ENDED
                else "no trace reached the grader: check the collector's exporter to it"
            )
            return {**failed, "steps": run.get("steps", 0), "fails": [why]}
        expected = fill(case, {k: str(v) for k, v in (entry.get("ids") or {}).items()})
        fails = grade(expected, run, TraceWorld(run))  # type: ignore[arg-type]
        answers = None
        if self.judge is not None and self.plan["rubric"]:
            answers = self._ask(run.get("task"), run)
            if self.calibration.get("gates"):
                fails += judge_failures(self.plan["rubric"], answers)
        got = {
            "fails": fails,
            "steps": run.get("steps", 0),
            "tokens": self.tokens.get(run_id, 0),
            "latency_ms": round(self.ms.get(run_id, 0.0)),
            "judge": answers,
        }
        self.graded[run_id] = got
        self._graded("tagged", fails)
        return got

    # --- untagged runs: production rules, sampled judge, rates ---
    def grade_production(self, run_id: str) -> None:
        run = self.fetch(run_id)
        if run.get("eval"):
            return
        task_type = str((run.get("task") or {}).get("type") or "")
        tools = sorted({str(e.get("tool")) for e in run.get("trace", []) if e.get("kind") == "tool_call"})
        about = {"run_ids": [run_id], "task_type": task_type, "tools": tools}
        broken = rule_failures(run)
        self._graded("production", broken)
        for rule in broken:
            self._signal("violation", rule, about, severity="sev2")
        if any(e.get("kind") == "tool_refused" for e in run.get("trace", [])):
            self._signal("case", "asked for a tool outside its allowlist", about)
        budgets, tolerance = self.plan["budgets"], float(self.plan.get("efficiency_tolerance", 0.2))
        used = {
            "steps": run.get("steps", 0),
            "tokens": self.tokens.get(run_id, 0),
            "latency_ms": self.ms.get(run_id, 0.0),
        }
        for metric, value in used.items():
            if metric in budgets:
                over = self._record(f"efficiency {metric}", value <= budgets[metric])
                if over is not None and over > tolerance:
                    self._signal(
                        "drift",
                        f"efficiency {metric}",
                        {**about, "share_over_budget": round(over, 3)},
                        severity="sev3",
                    )
        if self.judge is not None and self.plan["rubric"] and self.rand() < self.sample:
            answers = self._ask(run.get("task"), run)
            failed = judge_failures(self.plan["rubric"], answers)
            if failed and self.calibration.get("gates"):
                self._signal("case", failed[0], about)
            self._quality(task_type, not failed, about)

    def _record(self, key: str, ok: bool) -> float | None:
        """Adds a result to the key's window; returns the failing share once the window is full."""
        w = self.rates[key]
        w.append(ok)
        return None if len(w) < self.window else 1 - sum(w) / len(w)

    def _quality(self, task_type: str, ok: bool, about: dict[str, Any]) -> None:
        w = self.rates[f"quality {task_type}"]
        w.append(ok)
        # Production runs carry their own type (task.type); a plan task type lists the run types it
        # covers (`runs`), and the strictest threshold among them is the bar.
        bars = [float(t["threshold"]) for t in self.plan["task_types"] if task_type in (t.get("runs") or [])]
        if not bars or len(w) < 30:
            return
        n, passed = len(w), sum(w)
        upper = 1 - wilson_lower(n - passed, n)  # even the optimistic bound is under the bar
        if upper < max(bars):
            self._signal(
                "drift", f"quality {task_type}", {**about, "pass_rate": round(passed / n, 3)}, severity="sev3"
            )

    def _signal(self, kind: str, rule: str, about: dict[str, Any], severity: str = "") -> None:
        """At most one signal per kind, rule and task type per cooldown; the runs in between ride
        along with the next one."""
        key = f"{kind}|{rule}|{about.get('task_type', '')}"
        self.pending[key] += about["run_ids"]
        now = self.clock()
        if now - self.last_sent.get(key, -1e18) < self.cooldown_s:
            return
        self.last_sent[key] = now
        runs, self.pending[key] = self.pending[key], []
        body = {
            "kind": kind,
            "rule": rule,
            "severity": severity,
            **about,
            "run_ids": runs[-50:],
            "count": len(runs),
        }
        try:
            self.send(body)
            self.m.signals.labels(self.m.agent, kind, "sent").inc()
        except Exception:
            self.m.signals.labels(self.m.agent, kind, "failed").inc()
            self.mark("signals_failed")
            log.exception("could not send a %s signal", kind)

    def summary(self) -> dict[str, Any]:
        return {
            "kind": "summary",
            "rates": {
                k: {"runs": len(w), "passing": round(sum(w) / len(w), 3)} for k, w in self.rates.items() if w
            },
        }

    def work(self, settle_s: float = 5.0) -> None:
        """The worker: grades production runs a little after their last span, so their token and
        time spans have arrived too."""
        while True:
            run_id = self.todo.get()
            time.sleep(settle_s)
            try:
                self.grade_production(run_id)
            except Exception:
                log.exception("could not grade %s", run_id)


class Runs(BaseModel):
    runs: list[dict[str, Any]]


def create_app(
    grader: Grader, verify: Callable[[str], dict[str, Any]], evals_scope: str = "agent:evals"
) -> Any:
    app = FastAPI(title="evals-grader")

    def driver(authorization: str) -> None:
        try:
            claims = verify(authorization[7:]) if authorization.lower().startswith("bearer ") else None
        except Exception:  # noqa: BLE001
            claims = None
        if not claims:
            raise HTTPException(401, "Send the eval driver's bearer token.")
        raw = claims.get("scope") or claims.get("scp") or ""
        if evals_scope not in (set(raw.split()) if isinstance(raw, str) else set(raw)):
            raise HTTPException(403, f"The token needs the {evals_scope} scope.")

    @app.post("/v1/traces")
    async def traces(request: Request) -> Response:
        # From the product's collector, inside the cluster (a network policy admits only it).
        # A forged span can only make the grader fetch and grade a real run once.
        body = await request.body()
        if "json" in request.headers.get("content-type", ""):
            data, kind = json.loads(body or b"{}"), "application/json"
        else:
            data, kind = MessageToDict(ExportTraceServiceRequest.FromString(body)), "application/x-protobuf"
        grader.on_spans(spans_of(data))
        return Response(content=b"{}" if "json" in kind else b"", media_type=kind)

    @app.post("/suites/{suite}")
    def register(suite: str, body: Runs, authorization: str = Header(default="")) -> dict[str, Any]:
        driver(authorization)
        grader.register(suite, body.runs)
        return {"suite": suite, "runs": len(body.runs)}

    @app.get("/suites/{suite}")
    def verdict(suite: str, final: int = 0, authorization: str = Header(default="")) -> dict[str, Any]:
        driver(authorization)
        return grader.verdict(suite, bool(final))

    @app.get("/metrics")
    def metrics() -> Response:
        # Inside the cluster only (the grader's network policy); counts, never content.
        return Response(content=generate_latest(grader.m.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


def drive_release(agent: str, http: Any, send: Send, wait_s: float = 600) -> dict[str, Any]:
    """The driver, once per start, for this release: waits for the agent, runs the suite through
    this grader, and sends the verdict (no content: counts and failure reasons by case)."""
    from . import driver

    env = os.environ
    commit = env.get("EVALS_COMMIT", "")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):  # not up yet
            if http.get(f"{agent}/readyz").status_code == 200:
                break
        time.sleep(5)
    suite = f"{env.get('EVALS_ENVIRONMENT', 'env')}-{commit[:12] or int(time.time())}"
    try:
        failed, verdict = driver.run_suite(suite, junit="/tmp/evals-live.xml")  # noqa: S108  (read-only root)
    except Exception as exc:
        log.exception("the eval driver failed")
        failed, verdict = -1, {"error": f"{type(exc).__name__}: {exc}"}
    report = verdict.get("report") or {}
    body = {
        "kind": "verdict",
        "suite": suite,
        "commit": commit,
        "failed": failed,
        "tests": len(report.get("cases") or {}) + len(report.get("task_types") or {}),
        "fails": {
            k: v["fails"]
            for k, v in {**(report.get("cases") or {}), **(report.get("task_types") or {})}.items()
            if v.get("fails")
        },
        "error": verdict.get("error", ""),
    }
    log.info("valxel.evals %s", json.dumps(body))
    send(body)
    return body


def main() -> None:  # pragma: no cover  (wiring; the parts are tested)
    import httpx
    import uvicorn
    from valxel import telemetry

    from agent.api import jwt_verifier
    from agent.model import GatewayModel
    from agent.settings import Settings

    from .judge import calibrate, load_labels
    from .live import OAuthClient
    from .run import load_cases
    from .tiers import load_plan

    env, s = os.environ, Settings()
    agent = env["AGENT_URL"].rstrip("/")
    http = httpx.Client(timeout=30)
    token = OAuthClient.from_env("EVALS_GRADER", s.evals_read_scope, http)

    def fetch(run_id: str) -> dict[str, Any]:
        r = http.get(f"{agent}/eval/runs/{run_id}", headers={"Authorization": f"Bearer {token.get()}"})
        r.raise_for_status()
        out: dict[str, Any] = r.json()
        return out

    def send(body: dict[str, Any]) -> None:
        url = env.get("EVALS_SIGNALS_URL", "")
        if not url:
            log.warning("EVALS_SIGNALS_URL isn't set; not sent: %s", body.get("kind"))
            return
        body = {
            **body,
            "agent": env.get("EVALS_AGENT") or s.name,
            "environment": env.get("EVALS_ENVIRONMENT", ""),
        }
        http.post(
            url, json=body, headers={"Authorization": f"Bearer {env['EVALS_SIGNALS_TOKEN']}"}
        ).raise_for_status()

    plan, judge, calibration = load_plan(), None, None
    if env.get("EVALS_JUDGE", "off") == "on":
        judge = GatewayModel(
            base_url=s.gateway_url,
            api_key=s.gateway_key,
            model=s.model,
            max_tokens=s.max_tokens,
            agent=f"{s.name}-evals-judge",
        )
        calibration = calibrate(judge, plan, load_labels())
    agent_name = env.get("EVALS_AGENT") or s.name
    telemetry.setup_logging(f"{agent_name}-evals")
    grader = Grader(
        plan,
        load_cases(),
        fetch,
        send,
        judge=judge,
        calibration=calibration,
        sample=float(env.get("EVALS_JUDGE_SAMPLE", "0.05")),
        window=int(env.get("EVALS_WINDOW", "200")),
        metrics=Metrics(agent_name),
    )
    threading.Thread(target=grader.work, daemon=True).start()

    def daily() -> None:
        while True:
            time.sleep(float(env.get("EVALS_SUMMARY_S", "86400")))
            try:
                send(grader.summary())
                grader.m.signals.labels(grader.m.agent, "summary", "sent").inc()
            except Exception:
                grader.m.signals.labels(grader.m.agent, "summary", "failed").inc()
                grader.mark("signals_failed")
                log.exception("could not send the summary")

    def alive() -> None:
        while True:
            grader.report()
            time.sleep(300)

    threading.Thread(target=daily, daemon=True).start()
    threading.Thread(target=alive, daemon=True).start()

    if env.get("EVALS_DRIVE") == "true":
        # Dev and staging: test this release once the agent is ready, and tell the SDLC tool.
        threading.Thread(target=drive_release, args=(agent, http, send), daemon=True).start()
    app = create_app(grader, jwt_verifier(s), s.evals_scope)
    telemetry.setup(f"{agent_name}-evals", app=app)  # its own traces, to the plane's collector
    uvicorn.run(
        app,
        host="0.0.0.0",  # noqa: S104  (inside the container)
        port=int(env.get("EVALS_GRADER_PORT", "8090")),
    )


if __name__ == "__main__":
    main()

"""The eval driver: tests the deployed agent in dev or staging, the way a person uses it.

    python -m evals.driver --suite staging-<sha> [--trials K] [--case ID]

For every case in cases.jsonl and each of k trials (plan.yaml): seed the test tenant (live.py),
start a run through the agent's API tagged with its suite, case and trial, approve or reject its
proposed changes as the test reviewer (the case's `review`), and wait for it to end. Then it hands
the grader (grader.py) the list of runs and waits for its verdict on the suite, which it writes as
JUnit and JSON and returns as its exit code. In dev and staging the grader runs it once each
time it starts (EVALS_DRIVE=true, set by the platform's agent type) and sends the verdict to the
SDLC tool, which gates staging on it (`evals-staging`).

It never grades: the grader does, from the same spans and run records it reads in production.
Cases marked `"graph_only": true` (what the real tools can't stage, such as a tool timing out) run
only in the pull-request checks (run.py).

Settings, all from the environment the product gives the job:
  AGENT_URL           the deployed agent, e.g. http://intake-agent:8080
  EVALS_GRADER_URL    the grader (default: this pod's, http://127.0.0.1:8090)
  EVALS_SEED_URL      the product's test-tenant seeder (live.py)
  EVALS_TOKEN_URL     the product IdP's token endpoint
  EVALS_DRIVER_CLIENT_ID / _SECRET      starts tagged runs: agent:run agent:evals
  EVALS_REVIEWER_CLIENT_ID / _SECRET    the test reviewer: agent:review, in the test tenant
  EVALS_RUN_TIMEOUT_S (300), EVALS_SUITE_TIMEOUT_S (900)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .live import OAuthClient, Seeder, fill
from .run import load_cases
from .tiers import check_cases, load_plan, write_junit

ENDED = ("done", "stopped", "failed")


def drive(
    case: dict[str, Any],
    trial: int,
    suite: str,
    *,
    agent: str,
    http: httpx.Client,
    driver: OAuthClient,
    reviewer: OAuthClient,
    seeder: Seeder,
    timeout_s: float,
) -> tuple[str, dict[str, str]]:
    """One trial of one case against the deployed agent; returns its run id and the seeded ids
    (the grader fills them into the case's expectations)."""
    ids = seeder.seed(suite, case, trial)
    r = http.post(
        f"{agent}/runs",
        json={"task": fill(case["task"], ids), "eval": {"suite": suite, "case": case["id"], "trial": trial}},
        headers={
            "Authorization": f"Bearer {driver.get()}",
            "Idempotency-Key": f"{suite}:{case['id']}:{trial}",
        },
    )
    r.raise_for_status()
    run_id = str(r.json()["run_id"])
    deadline = time.monotonic() + timeout_s
    decided: set[str] = set()
    while time.monotonic() < deadline:
        run = http.get(f"{agent}/runs/{run_id}", headers={"Authorization": f"Bearer {driver.get()}"}).json()
        status = run.get("status")
        if status in ENDED:
            return run_id, ids
        waiting = run.get("waiting_for")
        if status in ("awaiting_review", "needs_attention") and waiting and str(waiting) not in decided:
            decided.add(str(waiting))
            review = case.get("review", "approve") if waiting.get("type") == "approval" else "stop"
            decision = {"decision": review} if isinstance(review, str) else dict(review)
            http.post(
                f"{agent}/runs/{run_id}/decision",
                json={**decision, "note": f"eval {suite} {case['id']} #{trial}"},
                headers={"Authorization": f"Bearer {reviewer.get()}"},
            ).raise_for_status()
            continue
        time.sleep(1)
    return run_id, ids  # still going: the grader counts it as not finished in time


def run_suite(
    suite: str, *, trials: int | None = None, only: str | None = None, junit: str = "", report: str = ""
) -> tuple[int, dict[str, Any]]:
    """Every case k times against the deployed agent; the grader's verdict and how many rows failed."""
    plan = load_plan()
    cases = [c for c in load_cases(only) if not c.get("graph_only")]
    if errors := check_cases(plan, cases):
        raise ValueError("; ".join(errors))
    k = trials or plan["k"]
    env = os.environ
    agent, grader = env.get("AGENT_URL", "").rstrip("/"), env.get("EVALS_GRADER_URL", "http://127.0.0.1:8090")
    if not agent:
        raise ValueError("set AGENT_URL")
    run_timeout = float(env.get("EVALS_RUN_TIMEOUT_S", "300"))
    suite_timeout = float(env.get("EVALS_SUITE_TIMEOUT_S", "900"))
    with httpx.Client(timeout=30) as http:
        driver = OAuthClient.from_env("EVALS_DRIVER", "agent:run agent:evals", http)
        reviewer = OAuthClient.from_env("EVALS_REVIEWER", "agent:review", http)
        seeder = Seeder(env.get("EVALS_SEED_URL", ""), driver, http)
        sent: list[dict[str, Any]] = []
        for case in cases:
            for trial in range(k):
                ids: dict[str, str] = {}
                try:
                    run_id, ids = drive(
                        case,
                        trial,
                        suite,
                        agent=agent,
                        http=http,
                        driver=driver,
                        reviewer=reviewer,
                        seeder=seeder,
                        timeout_s=run_timeout,
                    )
                except (httpx.HTTPError, RuntimeError) as exc:
                    run_id = ""  # never started: the grader counts the trial as failed
                    print(f"FAIL  {case['id']} #{trial + 1}: {exc}")
                sent.append({"case": case["id"], "trial": trial, "run_id": run_id, "ids": ids})
        auth = {"Authorization": f"Bearer {driver.get()}"}
        grader = grader.rstrip("/")
        http.post(f"{grader}/suites/{suite}", json={"runs": sent}, headers=auth).raise_for_status()
        deadline = time.monotonic() + suite_timeout
        while True:
            final = time.monotonic() > deadline
            verdict = http.get(f"{grader}/suites/{suite}", params={"final": int(final)}, headers=auth).json()
            if verdict.get("complete") or final:
                break
            time.sleep(5)
    failed = write_junit(junit or "reports/evals-live.xml", {"evals-live": verdict["report"]})
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(verdict, indent=2))
    return failed, verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, help="e.g. staging-<commit sha>; names the runs and the report")
    ap.add_argument("--trials", type=int)
    ap.add_argument("--case")
    ap.add_argument("--junit", default="reports/evals-live.xml")
    ap.add_argument("--report", default="reports/evals-live.json")
    args = ap.parse_args(argv)
    try:
        failed, verdict = run_suite(
            args.suite, trials=args.trials, only=args.case, junit=args.junit, report=args.report
        )
    except ValueError as exc:
        ap.error(str(exc))
    print(json.dumps({"suite": args.suite, "failed": failed, "judge": verdict.get("judge")}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

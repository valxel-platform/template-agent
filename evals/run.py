"""Agent evaluations.

  python -m evals.run                     replay recorded model responses (CI, every PR: offline, free)
  python -m evals.run --live              the real model through the LLM gateway (post-deploy in dev)
  python -m evals.run --live --record     ... and save the responses as the new recordings
  python -m evals.run --live --variant small     one prompt and model variant (variants.toml)
  python -m evals.run --live --all-variants      every variant, one test suite each (post-deploy)
  python -m evals.run --live --stage staging     the staging check, evals-staging

Live runs make k trials per case (plan.yaml) and apply the plan's tiers (tiers.py): must-pass
cases pass every trial, each quality task type's lower 95% bound reaches its threshold, and every
case stays within the budgets. The judge answers the rubric on live runs (judge.py). The tiers'
results go to --report as JSON.

Each case runs against the in-memory world, with a scripted reviewer, and is graded on what the
agent did. Replay catches regressions in the graph, prompts' plumbing and graders; live runs catch
model and prompt regressions. Results go to JUnit for the "evals / report" status.

With --perf, also writes the run's performance: the most model turns any case took, the 95th
percentile seconds per case, and the mean tokens per case (what a run costs), for perf/compare.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import build_graph
from agent.model import GatewayModel, Model, ScriptedModel
from agent.settings import Settings
from agent.tools import McpToolHost
from agent.variants import DEFAULT
from agent.variants import load as load_variants

from .graders import grade
from .judge import ask, calibrate, load_labels
from .judge import failures as judge_failures
from .tiers import aggregate, check_cases, load_plan
from .world import ALLOWED_TOOLS, READ_ONLY_TOOLS, World

HERE = Path(__file__).parent


class Recorder:
    def __init__(self, inner: Model) -> None:
        self.inner, self.responses = inner, []  # type: ignore[var-annotated]

    def respond(self, **kw: Any) -> dict[str, Any]:
        out = self.inner.respond(**kw)
        self.responses.append(out)
        return out


def load_cases(only: str | None = None) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in (HERE / "cases.jsonl").read_text().splitlines() if line.strip()]
    return [c for c in cases if not only or c["id"] == only]


def run_case(
    case: dict[str, Any], model: Model, max_steps: int = 8, variant: str | None = None
) -> tuple[dict[str, Any], World]:
    world = World(case.get("world"))
    tools = McpToolHost({"care": world.server}, ALLOWED_TOOLS, read_only=READ_ONLY_TOOLS)
    graph = build_graph(
        model=model, tools=tools, product="the care team", checkpointer=InMemorySaver(), variant=variant
    )
    cfg = {"configurable": {"thread_id": case["id"]}}
    graph.invoke({"run_id": case["id"], "task": case["task"], "max_steps": max_steps}, cfg)
    for _ in range(10):
        snap = graph.get_state(cfg)
        if not snap.interrupts:
            break
        waiting = snap.interrupts[0].value
        review = case.get("review", "approve") if waiting["type"] == "approval" else "stop"
        decision = {"decision": review} if isinstance(review, str) else dict(review)
        graph.invoke(Command(resume={**decision, "reviewer": "evals"}), cfg)
    v = graph.get_state(cfg).values
    return {
        "status": v.get("status"),
        "result": v.get("result", ""),
        "steps": v.get("steps", 0),
        "trace": v.get("trace", []),
        "messages": v.get("messages", []),
    }, world


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--case")
    ap.add_argument("--variant", help="run with this prompt and model variant (variants.toml)")
    ap.add_argument("--all-variants", action="store_true", help="every variant, one test suite each (--live)")
    ap.add_argument("--trials", type=int, help="trials per case (default: the plan's k live, 1 recorded)")
    ap.add_argument(
        "--stage",
        choices=["pr", "dev", "staging"],
        default="pr",
        help="staging names the suite evals-staging, the check the pipeline requires there",
    )
    ap.add_argument("--junit", default="reports/evals.xml")
    ap.add_argument("--report", default="reports/evals.json", help="the tiers' results as JSON")
    ap.add_argument("--perf", help="write turns, seconds and tokens per case as JSON here")
    args = ap.parse_args(argv)
    known = load_variants()
    names = sorted(known) if args.all_variants else [args.variant or DEFAULT]
    if (args.all_variants or (args.variant and args.variant != DEFAULT)) and not args.live:
        ap.error("variants other than default need --live: the recordings are the default variant's")
    unknown = [n for n in names if n not in known]
    if unknown:
        ap.error(f"no variant {', '.join(unknown)} in variants.toml")
    plan = load_plan()
    cases = load_cases(args.case)
    if errors := check_cases(plan, cases):
        ap.error("; ".join(errors))
    k = args.trials or (plan["k"] if args.live else 1)
    if k > 1 and not args.live:
        ap.error("more than one trial needs --live: a recording replays the same way every time")

    s = Settings()

    def gateway(agent: str) -> GatewayModel:
        return GatewayModel(
            base_url=s.gateway_url, api_key=s.gateway_key, model=s.model, max_tokens=s.max_tokens, agent=agent
        )

    judge: GatewayModel | None = None
    calibration: dict[str, Any] = {"gates": False, "why": "recorded run: the judge runs live only"}
    if args.live and plan["rubric"]:
        judge = gateway(f"{s.name}-evals-judge")
        calibration = calibrate(judge, plan, load_labels())

    base = "evals-staging" if args.stage == "staging" else "evals"
    suites = ET.Element("testsuites")
    failed_total = 0
    turns: list[int] = []
    seconds: list[float] = []
    tokens: list[int] = []
    reports: dict[str, Any] = {}
    for name in names:
        suite = ET.SubElement(suites, "testsuite", name=base if name == DEFAULT else f"{base}[{name}]")
        trials: dict[str, list[dict[str, Any]]] = {}
        for case in cases:
            cassette = HERE / "cassettes" / f"{case['id']}.json"
            trials[case["id"]] = []
            for trial in range(k):
                model: Any = (
                    Recorder(gateway(f"{s.name}-evals"))
                    if args.live
                    else ScriptedModel(json.loads(cassette.read_text()))
                )
                started = time.monotonic()
                steps = used_tokens = 0
                answers: dict[str, bool] | None = None
                try:
                    run, world = run_case(case, model, variant=name)
                    fails = grade(case, run, world)
                    used = model.responses if isinstance(model, Recorder) else _consumed(cassette, model)
                    steps, used_tokens = len(used), sum(_tokens(r) for r in used)
                    turns.append(steps)
                    tokens.append(used_tokens)
                    if judge:
                        answers = ask(judge, plan["rubric"], case["task"], run)
                        if calibration["gates"]:
                            fails += judge_failures(plan["rubric"], answers)
                except Exception as exc:  # noqa: BLE001  (a crash is a failed trial, not a failed suite)
                    fails = [f"{type(exc).__name__}: {exc}"]
                elapsed = time.monotonic() - started
                seconds.append(elapsed)
                trials[case["id"]].append(
                    {
                        "fails": fails,
                        "steps": steps,
                        "tokens": used_tokens,
                        "latency_ms": round(elapsed * 1000),
                        "judge": answers,
                    }
                )
                label = case["id"] if name == DEFAULT else f"{case['id']} [{name}]"
                if k > 1:
                    label += f" #{trial + 1}"
                print(f"{'FAIL' if fails else 'pass'}  {label}" + "".join(f"\n      {f}" for f in fails))
                if (
                    args.record
                    and trial == 0
                    and name == DEFAULT
                    and isinstance(model, Recorder)
                    and not fails
                ):
                    cassette.write_text(json.dumps(model.responses, indent=1))
        report = aggregate(plan, trials, cases, live=args.live)
        reports[name] = report
        rows = [
            (cid, r["fails"], sum(t["latency_ms"] for t in trials[cid]) / 1000)
            for cid, r in report["cases"].items()
        ]
        rows += [(f"quality {tid}", r["fails"], 0.0) for tid, r in report["task_types"].items()]
        failed = 0
        for test, fails, took in rows:
            tc = ET.SubElement(
                suite, "testcase", classname=suite.get("name", base), name=test, time=f"{took:.3f}"
            )
            if fails:
                failed += 1
                ET.SubElement(tc, "failure", message=fails[0]).text = "\n".join(fails)
        suite.set("tests", str(len(suite)))
        suite.set("failures", str(failed))
        print(f"{suite.get('name')}: {len(suite) - failed}/{len(suite)} passed, {k} trial(s) per case")
        for tid, r in report["task_types"].items():
            print(
                f"  {tid}: {r['passed']}/{r['trials']}, bound {r['lower_95']} vs {r['threshold']}"
            )
        failed_total += failed
    Path(args.junit).parent.mkdir(parents=True, exist_ok=True)
    root = suites if len(suites) > 1 else suites[0]
    ET.ElementTree(root).write(args.junit, encoding="utf-8", xml_declaration=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps({"judge": calibration, "variants": reports}, indent=2))
    if args.perf:
        ordered = sorted(seconds)
        perf = {
            "turns_max": max(turns or [0]),
            "run_p95_s": round(
                ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0, 3
            ),
            "tokens_per_run": round(sum(tokens) / max(1, len(tokens))),
        }
        Path(args.perf).parent.mkdir(parents=True, exist_ok=True)
        Path(args.perf).write_text(json.dumps(perf, indent=2))
        print(json.dumps(perf))
    return 1 if failed_total else 0


def _consumed(cassette: Path, model: Any) -> list[dict[str, Any]]:
    """The recorded responses this case used (the replay pops them in order)."""
    recorded = json.loads(cassette.read_text())
    return [r for r in recorded[: len(getattr(model, "calls", []))] if isinstance(r, dict)]


def _tokens(response: dict[str, Any]) -> int:
    usage = response.get("usage") or {}
    return int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)


if __name__ == "__main__":
    sys.exit(main())

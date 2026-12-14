"""The eval plan's tiers (Valxel ADR 0017), applied to a run's trials.

- must-pass: a case passes only when every one of its k trials passes (pass^k).
- quality: per task type, the lower 95% (Wilson) bound of the trials' pass rate must reach the
  plan's threshold, with at least min_cases cases. Recorded runs are deterministic, one trial each,
  so there every quality case must pass instead.
- efficiency: each case's mean steps, tokens and latency stay within the plan's budgets.
pass@k (any trial passed) is reported, never gated: users get one try.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import yaml

HERE = Path(__file__).parent
TIERS = ("must-pass", "quality", "efficiency")
DEFAULT_PLAN: dict[str, Any] = {
    "k": 5,
    "budgets": {"steps": 8, "tokens": 20000, "latency_ms": 30000},
    "judge": {"agreement": 0.9, "labels_min": 30},
    "task_types": [],
    "rubric": [],
}


def load_plan(path: Path = HERE / "plan.yaml") -> dict[str, Any]:
    plan = {**DEFAULT_PLAN, **(yaml.safe_load(path.read_text()) if path.exists() else {})}
    plan["budgets"] = {**DEFAULT_PLAN["budgets"], **(plan.get("budgets") or {})}
    plan["judge"] = {**DEFAULT_PLAN["judge"], **(plan.get("judge") or {})}
    return plan


def check_cases(plan: dict[str, Any], cases: list[dict[str, Any]]) -> list[str]:
    """What's wrong with the cases against the plan: an unknown tier or task type."""
    types = {t["id"] for t in plan["task_types"]}
    errors = []
    for c in cases:
        tier = c.get("tier", "quality")
        if tier not in TIERS:
            errors.append(f"{c['id']}: tier {tier!r} is not one of {', '.join(TIERS)}")
        if tier == "quality" and types and c.get("task_type") not in types:
            errors.append(f"{c['id']}: task_type {c.get('task_type')!r} is not in plan.yaml")
    return errors


Z2 = 1.96**2  # 95%


def wilson_lower(passed: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = passed / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / (1 + z * z / n)


def aggregate(
    plan: dict[str, Any], trials: dict[str, list[dict[str, Any]]], cases: list[dict[str, Any]], *, live: bool
) -> dict[str, Any]:
    """trials: case id -> [{fails, steps, tokens, latency_ms}]. Returns the report: per case and per
    task type, each with `fails` (empty when it passes)."""
    budgets = plan["budgets"]
    by_id = {c["id"]: c for c in cases}
    out_cases: dict[str, Any] = {}
    for cid, ts in trials.items():
        case = by_id[cid]
        tier = case.get("tier", "quality")
        passed = sum(1 for t in ts if not t["fails"])
        fails: list[str] = []
        if tier == "must-pass" or not live:
            # pass^k for must-pass; one deterministic trial per case in recorded runs.
            fails += [f"trial {i + 1}: {f}" for i, t in enumerate(ts) for f in t["fails"][:1]]
        mean = {m: sum(t[m] for t in ts) / len(ts) for m in ("steps", "tokens", "latency_ms")}
        for m, v in mean.items():
            if m in budgets and v > budgets[m]:
                fails.append(f"mean {m} {v:.0f} over the budget of {budgets[m]}")
        out_cases[cid] = {
            "tier": tier,
            "task_type": case.get("task_type"),
            "source": case.get("source", "hand"),
            "trials": len(ts),
            "passed": passed,
            "pass_hat_k": passed == len(ts),
            "pass_at_k": passed > 0,
            # Why trials failed, gating or not (a quality case's failures count toward its bound).
            "trial_fails": [f"trial {i + 1}: {t['fails'][0]}" for i, t in enumerate(ts) if t["fails"]],
            **{f"mean_{m}": round(v, 1) for m, v in mean.items()},
            "fails": fails,
        }
    task_types: dict[str, Any] = {}
    if live:
        for t in plan["task_types"]:
            mine = [r for r in out_cases.values() if r["tier"] == "quality" and r["task_type"] == t["id"]]
            n = sum(r["trials"] for r in mine)
            ok = sum(r["passed"] for r in mine)
            lower = wilson_lower(ok, n)
            fails = []
            if len(mine) < t.get("min_cases", 1):
                fails.append(f"{len(mine)} cases, the plan asks for {t.get('min_cases', 1)}")
            best = wilson_lower(n, n)
            if best < t["threshold"]:
                # Even every trial passing can't show the threshold: the plan needs more trials.
                need = math.ceil(t["threshold"] * Z2 / (1 - t["threshold"])) if t["threshold"] < 1 else None
                fails.append(
                    f"{n} trials can show at most {best:.2f}; the threshold {t['threshold']} needs "
                    f"{need or 'unlimited'} (more cases or a larger k)"
                )
            elif lower < t["threshold"]:
                fails.append(
                    f"lower 95% bound {lower:.2f} ({ok}/{n} trials) under the threshold {t['threshold']}"
                )
            task_types[t["id"]] = {
                "trials": n,
                "passed": ok,
                "lower_95": round(lower, 3),
                "threshold": t["threshold"],
                "fails": fails,
            }
    return {
        "live": live,
        "k": max((len(t) for t in trials.values()), default=0),
        "cases": out_cases,
        "task_types": task_types,
    }


def write_junit(path: str, reports: dict[str, dict[str, Any]]) -> int:
    """One test suite per report (a row per case, and per task type in live runs), for the
    pipeline's report status; prints a summary and returns how many rows failed."""
    root = ET.Element("testsuites")
    failed_total = 0
    for name, report in reports.items():
        suite = ET.SubElement(root, "testsuite", name=name)
        rows = [
            (cid, r["fails"], r["mean_latency_ms"] * r["trials"] / 1000) for cid, r in report["cases"].items()
        ]
        rows += [(f"quality {tid}", r["fails"], 0.0) for tid, r in report["task_types"].items()]
        failed = 0
        for test, fails, took in rows:
            tc = ET.SubElement(suite, "testcase", classname=name, name=test, time=f"{took:.3f}")
            if fails:
                failed += 1
                ET.SubElement(tc, "failure", message=fails[0]).text = "\n".join(fails)
        suite.set("tests", str(len(rows)))
        suite.set("failures", str(failed))
        print(f"{name}: {len(rows) - failed}/{len(rows)} passed, {report['k']} trial(s) per case")
        for tid, r in report["task_types"].items():
            print(f"  {tid}: {r['passed']}/{r['trials']}, bound {r['lower_95']} vs {r['threshold']}")
        failed_total += failed
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root if len(root) > 1 else root[0]).write(path, encoding="utf-8", xml_declaration=True)
    return failed_total

"""agent.yaml, which the platform turns into AGENT_ALLOWED_TOOLS, AGENT_READ_ONLY_TOOLS and
AGENT_FACT_CHECK_TOOL on deploy."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

TOOL = re.compile(r"^[a-z0-9][a-z0-9_-]*__[a-z0-9_][a-z0-9_-]*$")


SPEC = yaml.safe_load((Path(__file__).resolve().parents[1] / "agent.yaml").read_text())


def test_read_tools_are_named_exactly_and_never_need_approval_too() -> None:
    tools = SPEC["tools"]
    assert all(TOOL.match(t) for t in tools["read_only"])  # no wildcard runs without a person
    assert not set(tools["read_only"]) & set(tools["approval"])


def test_the_domain_is_none_or_a_standard_with_a_read_only_check() -> None:
    domain = SPEC.get("domain", "none")
    if domain != "none":
        assert set(domain) == {"standard", "check"} and domain["standard"]
        assert domain["check"] in SPEC["tools"]["read_only"]  # checking changes nothing

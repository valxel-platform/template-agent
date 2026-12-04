"""VX-17 in the agent's own code: every MCP call carries a token exchanged for its one server, for
the person behind the step (delegation.py), and nothing gets around that. These tests run in every
product agent made from this template (ADR 0008, fix 11), so generated code that builds its own MCP
client, or holds a fixed token, fails CI before the G5 review."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.tools import McpToolHost

SRC = Path(__file__).resolve().parent.parent / "src" / "agent"
# The one module that opens MCP connections, and only through McpToolHost.bearer().
MCP_CLIENT_HOME = SRC / "tools.py"
# Credential-shaped literals: a bearer header with a value, or a known token prefix.
FIXED = re.compile(
    r"(?i)(bearer\s+[A-Za-z0-9._~+/-]{16,}|\b(ghp|ghs|github_pat|sk|xox[bp])_[A-Za-z0-9]{16,})"
)


def _modules() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)


def test_only_the_tool_host_opens_mcp_connections() -> None:
    """An MCP client built anywhere else wouldn't get its per-server token."""
    for path in _modules():
        if path == MCP_CLIENT_HOME:
            continue
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                assert not name.startswith("mcp.client"), (
                    f"{path.relative_to(SRC.parent)} imports {name}: call MCP servers through "
                    "McpToolHost, which exchanges a token for each server (VX-17)"
                )


def test_the_tool_host_sends_only_bearer_tokens_it_exchanged() -> None:
    """In tools.py, the Authorization header is built from bearer() and nothing else."""
    tree = ast.parse(MCP_CLIENT_HOME.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if isinstance(key, ast.Constant) and str(key.value).lower() == "authorization":
                    used = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
                    assert used <= {"token"}, "the Authorization header must come from bearer()"
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "token" for t in n.targets)
    ]
    assert calls and all(
        isinstance(c.value, ast.Call) and getattr(c.value.func, "attr", "") == "bearer" for c in calls
    ), "token = self.bearer(...) is the only way a token is made here"


def test_no_fixed_token_in_the_code() -> None:
    for path in _modules():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            assert not FIXED.search(line), (
                f"{path.relative_to(SRC.parent)}:{n} holds what looks like a fixed token"
            )


def _settings(environment: str, audience: str) -> SimpleNamespace:
    server = SimpleNamespace(name="care", url="http://care/mcp", audience=audience, scopes=lambda: ("r", "w"))
    return SimpleNamespace(
        environment=environment,
        mcp_servers=[server],
        allowed_tools=[],
        read_only_tools=[],
        name="intake-agent",
        token_url="",
        client_id="",
    )


def test_a_deployed_agent_refuses_a_server_without_an_audience(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.tools as tools

    monkeypatch.setattr(tools.delegation, "from_settings", lambda s: None)
    with pytest.raises(RuntimeError, match="without an audience: care"):
        McpToolHost.from_settings(_settings("production", ""))
    assert McpToolHost.from_settings(_settings("local", "")).bearer("care") is None  # local work only
    assert McpToolHost.from_settings(_settings("production", "care-mcp")).audiences["care"][0] == "care-mcp"

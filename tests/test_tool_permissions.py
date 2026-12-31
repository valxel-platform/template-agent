from typing import Any

import httpx
import pytest

from agent import delegation
from agent.settings import McpServer, Settings
from agent.tools import McpToolHost, ToolError


def configured() -> Settings:
    return Settings(
        environment="production",
        mcp_servers=[
            McpServer(
                name="care",
                url="https://care/mcp",
                audience="care-mcp",
                permissions={"read": "care.read", "propose": "care.propose"},
            )
        ],
        allowed_tools=["care__read", "care__propose"],
        read_only_tools=["care__read"],
        proposal_tools=["care__propose"],
    )


def test_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []

    class Issuer:
        def for_person(self, person: str, audience: str, scope: str) -> str:
            calls.append((person, audience, scope))
            return "issued"

    monkeypatch.setattr(delegation, "from_settings", lambda _: Issuer())
    host = McpToolHost.from_settings(configured())
    with pytest.raises(ToolError):
        host.bearer("care", listing=True)
    with delegation.acting_for("first"):
        host.bearer("care", listing=True)
        host.bearer("care", remote="read")
        host.bearer("care", remote="propose", write=True)
        with pytest.raises(ToolError):
            host.bearer("care", remote="unmapped")
    with delegation.acting_for("second"):
        host.bearer("care", listing=True)
    assert calls == [
        ("first", "care-mcp", ""),
        ("first", "care-mcp", "care.read"),
        ("first", "care-mcp", "care.propose"),
        ("second", "care-mcp", ""),
    ]


def test_deployed_mapping_is_explicit() -> None:
    settings = configured()
    settings.allowed_tools = ["care__*"]
    with pytest.raises(RuntimeError, match="Missing explicit"):
        McpToolHost.from_settings(settings)
    settings = configured()
    settings.mcp_servers[0].permissions["read"] = "care.read care.write"
    with pytest.raises(RuntimeError, match="Invalid MCP"):
        McpToolHost.from_settings(settings)
    settings = configured()
    settings.mcp_servers *= 2
    with pytest.raises(RuntimeError, match="unique"):
        McpToolHost.from_settings(settings)


def test_health_uses_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: httpx.URL, **kwargs: Any) -> httpx.Response:
        assert str(url) == "https://care/healthz"
        assert kwargs == {"timeout": 2.0, "follow_redirects": False}
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    McpToolHost.from_settings(configured()).check_ready()


def test_routes_are_design_inputs() -> None:
    cfg = configured()
    assert McpToolHost.from_settings(cfg).routes == {"care__read": "read", "care__propose": "proposal"}
    cfg.direct_adrs = {"care__propose": "0007"}
    with pytest.raises(RuntimeError, match="one route"):
        McpToolHost.from_settings(cfg)
    cfg.proposal_tools = []
    assert McpToolHost.from_settings(cfg).routes["care__propose"] == "direct"
    cfg.direct_adrs = {"care__propose": " "}
    with pytest.raises(RuntimeError, match="approved ADR"):
        McpToolHost.from_settings(cfg)
    cfg.direct_adrs = {}
    with pytest.raises(RuntimeError, match="exactly one"):
        McpToolHost.from_settings(cfg)

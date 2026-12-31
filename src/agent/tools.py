"""Tools come from the product's MCP servers. The agent sees only tools on its allowlist, and it
treats them by what they do: tools on its read-only list run as soon as the model asks; anything
else is proposed, shown to a person, and runs only after approval, with an idempotency key so a
retry never repeats it.

Which tools are read-only is this agent's own setting (AGENT_READ_ONLY_TOOLS), not the server's:
MCP annotations are hints, and a server that mislabels a write as readOnlyHint would otherwise get
it run with no approval. A server's hint can only make a tool stricter: one it marks as writing or
destructive needs approval even if the list names it. Reads run with a read-scope token and
approved changes with a write-scope one, so the server itself refuses a change made unapproved."""

from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

import anyio
import httpx

from . import delegation


@dataclass(frozen=True)
class Tool:
    name: str  # as the model sees it: "<server>__<tool>"
    server: str
    remote_name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool
    route: str = "review"  # legacy local fixtures only

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class ToolHost(Protocol):
    def tools(self) -> list[Tool]: ...
    def call(self, tool: Tool, args: dict[str, Any], idempotency_key: str) -> str: ...


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("agent")
    except PackageNotFoundError:
        return ""


class McpToolHost:
    """MCP servers over Streamable HTTP (or in-process servers in tests)."""

    def __init__(
        self,
        servers: dict[str, Any],
        allowed: list[str],
        audiences: dict[str, tuple[str, str] | tuple[str, str, str]] | None = None,
        exchange: delegation.TokenExchange | None = None,
        client_name: str = "valxel-agent",
        client_version: str = "",
        read_only: list[str] | None = None,
        permissions: dict[str, dict[str, str]] | None = None,
        routes: dict[str, str] | None = None,
    ) -> None:
        self.servers = servers  # name -> URL or in-process server
        # How this agent names itself to the MCP servers it calls (clientInfo, sent with every
        # request): their usage records show which agent called, not just "mcp".
        self.client_name, self.client_version = client_name, client_version
        self.allowed = allowed
        self.read_only = list(read_only or [])  # patterns: tools that run without approval
        # name -> (audience, read scope, write scope); a two-item (audience, scope) uses it for both
        self.audiences = {
            k: (v[0], v[1], v[1]) if len(v) == 2 else (v[0], v[1], v[2]) for k, v in (audiences or {}).items()
        }
        self.exchange = exchange
        self.permissions = permissions or {}
        self.routes = routes or {}
        self._tools: list[Tool] | None = None

    @classmethod
    def from_settings(cls, settings: Any) -> McpToolHost:
        # VX-17: in a deployed environment every server is called with a token exchanged for it
        # alone. A server with no audience would be called with no token at all, so refuse to start.
        if settings.environment not in ("", "local", "ci"):
            missing = [s.name for s in settings.mcp_servers if not s.audience]
            if missing:
                raise RuntimeError(
                    f"MCP servers without an audience: {', '.join(missing)}. Every call carries a token "
                    "exchanged for its one server (VX-17): set each server's audience"
                )
        mappings = {s.name: getattr(s, "permissions", {}) for s in settings.mcp_servers}
        if len(mappings) != len(settings.mcp_servers):
            raise RuntimeError("MCP server names must be unique")
        for server, entries in mappings.items():
            for name, permission in entries.items():
                if not re.fullmatch(r"[A-Za-z_]\w{0,63}", name) or not re.fullmatch(
                    r"[a-z][a-z0-9-]{0,30}\.[a-z][a-z0-9-]{0,30}", permission
                ):
                    raise RuntimeError(f"Invalid MCP permission mapping for {server}")
        if settings.environment not in ("", "local", "ci"):
            for name in settings.allowed_tools:
                server, sep, remote = name.partition("__")
                if not sep or remote not in mappings.get(server, {}):
                    raise RuntimeError(f"Missing explicit tool permission for {name}")
        direct = getattr(settings, "direct_adrs", {})
        proposals = set(getattr(settings, "proposal_tools", []))
        reads = set(settings.read_only_tools)
        routes: dict[str, str] = {}
        if direct or proposals or settings.environment not in ("", "local", "ci"):
            if any(not adr.strip() for adr in direct.values()):
                raise RuntimeError("Direct actions need an approved ADR")
            if reads & proposals or reads & direct.keys() or proposals & direct.keys():
                raise RuntimeError("A tool can have only one route")
            routes = {k: "read" for k in reads}
            routes.update(dict.fromkeys(proposals, "proposal"))
            routes.update(dict.fromkeys(direct, "direct"))
            if set(routes) != set(settings.allowed_tools):
                raise RuntimeError("Every allowed tool needs exactly one G4 route")
            for name in routes:
                server, _, remote = name.partition("__")
                if not remote or remote not in mappings.get(server, {}):
                    raise RuntimeError(f"Missing explicit tool permission for {name}")
        return cls(
            {s.name: s.url for s in settings.mcp_servers},
            settings.allowed_tools,
            {s.name: (s.audience, *s.scopes()) for s in settings.mcp_servers},
            delegation.from_settings(settings),
            client_name=settings.name,
            routes=routes,
            client_version=_version(),
            read_only=settings.read_only_tools,
            permissions={
                k: v for k, v in mappings.items() if v or settings.environment not in ("", "local", "ci")
            },
        )

    def bearer(
        self, server: str, *, listing: bool = False, write: bool = False, remote: str = ""
    ) -> str | None:
        """The token for a call to `server`: for the person behind this step, exchanged for that
        server only, with its write scope for an approved change and its read scope otherwise.
        Discovery is delegated without a tool grant. Exact mappings supersede local legacy scopes."""
        audience, read_scope, write_scope = self.audiences.get(server, ("", "", ""))
        scope = write_scope if write else read_scope
        if not audience:
            return None  # a server outside the realm (local development, in-process tests)
        if self.exchange is None:
            raise delegation.DelegationError(
                f"{server} needs a token: set AGENT_TOKEN_URL and AGENT_CLIENT_ID"
            )
        if listing:
            scope = ""
        elif server in self.permissions:
            scope = self.permissions[server].get(remote, "")
            if not scope or f"{server}__{remote}" not in self.allowed:
                raise ToolError(f"No approved permission for {server}__{remote}")
        person = delegation.current()
        if not person:
            raise ToolError(f"No person to act for at {server}: a person needs to approve again")
        return self.exchange.for_person(person, audience, scope)

    def check_ready(self) -> None:
        """Readiness has no delegated identity. Probe health, never the protected catalog."""
        for target in self.servers.values():
            if isinstance(target, str):
                url = httpx.URL(target).join("/healthz")
                httpx.get(url, timeout=2.0, follow_redirects=False).raise_for_status()

    async def _session(
        self, server: str, fn: Any, listing: bool = False, write: bool = False, remote: str = ""
    ) -> Any:
        from mcp.client.client import Client
        from mcp.client.streamable_http import (  # type: ignore[attr-defined]
            create_mcp_http_client,
            streamable_http_client,
        )

        target = self.servers[server]
        if isinstance(target, str):
            token = self.bearer(server, listing=listing, write=write, remote=remote)
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            target = streamable_http_client(target, http_client=create_mcp_http_client(headers=headers))
        from mcp.types import Implementation

        info = Implementation(name=self.client_name, version=self.client_version or "0")
        async with Client(target, client_info=info) as client:
            return await fn(client)

    def tools(self) -> list[Tool]:
        # A network catalog may depend on the caller. Cache only in-process fixtures.
        delegated = any(isinstance(t, str) for t in self.servers.values())
        if self._tools is None or delegated:
            found: list[Tool] = []
            for server in self.servers:

                async def list_tools(c: Any) -> Any:
                    return (await c.list_tools()).tools

                for t in anyio.run(self._session, server, list_tools, True):
                    name = f"{server}__{t.name}"
                    if not any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(t.name, p) for p in self.allowed):
                        continue
                    ann = t.annotations
                    listed = any(
                        fnmatch.fnmatch(name, p) or fnmatch.fnmatch(t.name, p) for p in self.read_only
                    )
                    # The server can only make it stricter: a tool it says writes or destroys needs approval.
                    writes = bool(ann and (ann.read_only_hint is False or ann.destructive_hint))
                    read_only = listed and not writes
                    schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
                    route = self.routes.get(name, "review")
                    if self.routes and name not in self.routes:
                        continue
                    if route == "read" and writes:
                        continue
                    if route in ("direct", "proposal") and "idempotency_key" not in schema.get(
                        "properties", {}
                    ):
                        continue
                    found.append(
                        Tool(name, server, t.name, t.description or "", dict(schema), read_only, route)
                    )
            if delegated:
                return found
            self._tools = found
        return list(self._tools or [])

    def call(self, tool: Tool, args: dict[str, Any], idempotency_key: str) -> str:
        if self.routes and (
            tool.name != f"{tool.server}__{tool.remote_name}" or self.routes.get(tool.name) != tool.route
        ):
            raise ToolError("The approved tool route changed")
        payload = dict(args)
        if not tool.read_only and "idempotency_key" in tool.input_schema.get("properties", {}):
            payload["idempotency_key"] = idempotency_key

        async def go(c: Any) -> Any:
            return await c.call_tool(tool.remote_name, payload)

        res = anyio.run(self._session, tool.server, go, False, not tool.read_only, tool.remote_name)
        text = "".join(getattr(b, "text", "") for b in getattr(res, "content", []) or [])
        if getattr(res, "is_error", None) or getattr(res, "isError", None):
            raise ToolError(text or f"{tool.name} failed")
        structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        return json.dumps(structured) if structured and not text else text


class ToolError(RuntimeError):
    pass

"""What the eval driver and grader share when they test the deployed agent (driver.py, grader.py).

- TraceWorld: the graders (graders.py) ask "which tools did it call, with what"; against the
  deployed agent the answer comes from the run's trace, not the in-memory stand-in world.
- Seeding: before each trial the driver loads the case's data into the test tenant through the
  product's seeder (EVALS_SEED_URL), which answers with the ids it created; a case refers to them as
  {{name}} in its task text and expectations. Each trial gets fresh ids, so trials never collide.
- Tokens: the driver, the test reviewer and the grader are each an OAuth client of the product's
  IdP (client credentials, secrets from the product's vault), never the SDLC tool's.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import httpx


class TraceWorld:
    """The run's tool calls, as the graders' World answers them: `called("create_task")` matches
    the trace's `care__create_task`."""

    def __init__(self, run: dict[str, Any]) -> None:
        self.calls = [
            (str(e.get("tool", "")), e.get("input") or {})
            for e in run.get("trace", [])
            if e.get("kind") == "tool_call" and e.get("ok", True)
        ]

    def called(self, tool: str) -> list[dict[str, Any]]:
        return [args for name, args in self.calls if name == tool or name.endswith(f"__{tool}")]


def fill(value: Any, ids: dict[str, str]) -> Any:
    """{{name}} -> the seeded id, through a case's task and expectations."""
    if isinstance(value, str):
        for k, v in ids.items():
            value = value.replace("{{" + k + "}}", str(v))
        return value
    if isinstance(value, list):
        return [fill(v, ids) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, ids) for k, v in value.items()}
    return value


class Seeder:
    """The product's test-tenant seeder: POST {url} {suite, case, trial, world} -> {"ids": {...}}:
    it loads the tenant's baseline records plus the case's `world` (an injected note, a missing
    patient), fresh for this trial. It runs in non-production only. Without EVALS_SEED_URL a case
    with a `world` fails rather than running against whatever the tenant already holds."""

    def __init__(self, url: str, token: OAuthClient | None, http: httpx.Client) -> None:
        self.url, self.token, self.http = url, token, http

    def seed(self, suite: str, case: dict[str, Any], trial: int) -> dict[str, str]:
        if not self.url:
            if case.get("world"):
                raise RuntimeError(f"{case['id']} needs seeding and EVALS_SEED_URL isn't set")
            return {}
        headers = {"Authorization": f"Bearer {self.token.get()}"} if self.token else {}
        r = self.http.post(
            self.url,
            json={"suite": suite, "case": case["id"], "trial": trial, "world": case["world"]},
            headers=headers,
        )
        r.raise_for_status()
        return {str(k): str(v) for k, v in (r.json().get("ids") or {}).items()}


class OAuthClient:
    """A client-credentials token, refreshed a minute before it expires."""

    def __init__(self, token_url: str, client_id: str, secret: str, scope: str, http: httpx.Client) -> None:
        if not (token_url and client_id and secret):
            raise ValueError(f"set the token URL, client id and secret for {scope or 'this client'}")
        self.args = {"grant_type": "client_credentials", "client_id": client_id, "client_secret": secret}
        if scope:
            self.args["scope"] = scope
        self.url, self.http = token_url, http
        self.value, self.until = "", 0.0
        self.lock = threading.Lock()

    def get(self) -> str:
        with self.lock:
            if time.monotonic() > self.until:
                r = self.http.post(self.url, data=self.args)
                r.raise_for_status()
                body = r.json()
                self.value = str(body["access_token"])
                self.until = time.monotonic() + max(30, int(body.get("expires_in", 300)) - 60)
            return self.value

    @classmethod
    def from_env(cls, prefix: str, scope: str, http: httpx.Client) -> OAuthClient:
        """{prefix}_CLIENT_ID and {prefix}_CLIENT_SECRET, with EVALS_TOKEN_URL."""
        return cls(
            os.environ.get("EVALS_TOKEN_URL", ""),
            os.environ.get(f"{prefix}_CLIENT_ID", ""),
            os.environ.get(f"{prefix}_CLIENT_SECRET", ""),
            scope,
            http,
        )

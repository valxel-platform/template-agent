"""T-173: the trace survives this component. A request that arrives with a W3C `traceparent` is a
span in the caller's trace, and the calls it makes to other services carry that same trace on.
These fail if telemetry.setup stops instrumenting FastAPI or httpx."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent import telemetry

Downstream = tuple[str, list[dict[str, str]]]
TRACE, PARENT = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
SPANS = InMemorySpanExporter()


@pytest.fixture
def downstream() -> Iterator[Downstream]:
    """Another service, on localhost: what each call to it carried."""
    seen: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api", seen
    server.shutdown()


def _app(url: str) -> FastAPI:
    app = FastAPI()

    @app.get("/work")
    def work() -> dict[str, str]:
        httpx.get(url, timeout=5)
        return {"ok": "yes"}

    telemetry.setup("trace-test", app=app, exporter=SPANS)
    return app


def test_a_request_joins_the_callers_trace_and_carries_it_to_what_it_calls(downstream: Downstream) -> None:
    url, seen = downstream
    SPANS.clear()
    with TestClient(_app(url)) as client:
        r = client.get("/work", headers={"traceparent": f"00-{TRACE}-{PARENT}-01"})
    assert r.status_code == 200
    server = [s for s in SPANS.get_finished_spans() if s.kind.name == "SERVER"]
    assert server and all(f"{s.context.trace_id:032x}" == TRACE for s in server)
    assert server[0].parent is not None and f"{server[0].parent.span_id:016x}" == PARENT
    [call] = seen
    _, trace_id, span_id, flags = call["traceparent"].split("-")
    assert trace_id == TRACE and span_id != PARENT and flags == "01"


def test_without_a_traceparent_the_request_starts_a_trace_of_its_own(downstream: Downstream) -> None:
    url, seen = downstream
    with TestClient(_app(url)) as client:
        client.get("/work")
    [call] = seen
    assert call["traceparent"].split("-")[1] not in (TRACE, "0" * 32)

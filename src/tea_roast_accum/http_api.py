from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from tea_roast_accum.orchestrator import TeaRoastOrchestrator
from tea_roast_accum.tea_epoch_ledger.types import EpochConflictError, LedgerStateError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and ledger health status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/tea/batches",
        "summary": "Submit fixation drum and rolling press batch for aligned accumulation",
    },
    {
        "method": "GET",
        "path": "/api/v1/tea/ledger",
        "summary": "Inspect active rule epoch, commits, and fermentation snapshots",
    },
    {
        "method": "GET",
        "path": "/api/v1/tea/audit",
        "summary": "Inspect over-fermentation drift verdict, quarantined drums, and parity",
    },
    {
        "method": "POST",
        "path": "/api/v1/tea/rollback",
        "summary": "Roll back or switch active rule epoch under optimistic lock",
    },
)


class TeaHttpRouter:
    """Framework-free HTTP request dispatcher decoupled from socket transport."""

    def __init__(self, orchestrator: TeaRoastOrchestrator) -> None:
        self._orchestrator = orchestrator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                return int(HTTPStatus.OK), self._orchestrator.get_health()
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {
                    "service": "tea-roast-accum",
                    "routes": list(ROUTE_TABLE),
                }
            if verb == "GET" and path == "/api/v1/tea/ledger":
                limit = int(query.get("limit", ["20"])[0])
                return int(HTTPStatus.OK), self._orchestrator.get_ledger_view(limit=limit)
            if verb == "GET" and path == "/api/v1/tea/audit":
                return int(HTTPStatus.OK), self._orchestrator.get_audit_view()
            if verb == "POST" and path == "/api/v1/tea/batches":
                payload = self._parse_json_object(body_bytes)
                batch_key = str(payload.get("batch_key", ""))
                samples = payload.get("samples", [])
                if not isinstance(samples, list):
                    raise ValueError("'samples' must be a JSON array")
                watermark_raw = payload.get("watermark_ms")
                watermark_ms = None if watermark_raw is None else int(watermark_raw)
                micro_batch_size = int(payload.get("micro_batch_size", 4))
                retract_keys = payload.get("retract_keys", [])
                if not isinstance(retract_keys, list):
                    raise ValueError("'retract_keys' must be a JSON array")
                packing_policy = str(payload.get("packing_policy", "canonical"))
                result = self._orchestrator.submit_batch(
                    batch_key=batch_key,
                    raw_samples=samples,
                    watermark_ms=watermark_ms,
                    micro_batch_size=micro_batch_size,
                    retract_keys=[str(k) for k in retract_keys],
                    packing_policy=packing_policy,
                )
                return int(HTTPStatus.OK), result
            if verb == "POST" and path == "/api/v1/tea/rollback":
                payload = self._parse_json_object(body_bytes)
                if "expected_epoch" not in payload or "target_epoch" not in payload:
                    raise ValueError("Both 'expected_epoch' and 'target_epoch' are required")
                outcome = self._orchestrator.rollback_epoch(
                    expected_epoch=int(payload["expected_epoch"]),
                    target_epoch=int(payload["target_epoch"]),
                    reason=str(payload.get("reason", "http-rollback")),
                )
                return int(HTTPStatus.OK), outcome
            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "method": verb,
                "path": path,
            }
        except json.JSONDecodeError as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "invalid_json",
                "detail": str(exc),
            }
        except EpochConflictError as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "epoch_conflict",
                "detail": str(exc),
            }
        except (LedgerStateError, ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.UNPROCESSABLE_ENTITY), {
                "error": "validation_error",
                "detail": str(exc),
            }

    @staticmethod
    def _parse_json_object(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded


def create_server(
    host: str,
    port: int,
    orchestrator: TeaRoastOrchestrator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to TeaHttpRouter."""
    router = TeaHttpRouter(orchestrator)

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, int(port)), _Handler)

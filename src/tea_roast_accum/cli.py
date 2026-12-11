from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from tea_roast_accum.http_api import create_server
from tea_roast_accum.orchestrator import TeaRoastOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tea-roast-accum",
        description="Tea fixation drum and rolling press batch-numeric alignment CLI",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="SQLite ledger database path (defaults to in-memory)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run synthetic tea roasting pipeline and print JSON summary")
    sub.add_parser("run", help="Alias for demo")

    sub.add_parser(
        "lot-demo",
        help="Run morning-dew/noon-sun mixed-drum lot release, packing plan, and split-order equivalence",
    )

    bench_p = sub.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total synthetic samples to stream")
    bench_p.add_argument("--batches", type=int, default=10, help="Number of streaming batches")

    sub.add_parser(
        "fault-replay",
        help="Verify five-regime parity, retraction, idempotency, and epoch rollback",
    )
    sub.add_parser("fuzz", help="Alias for fault-replay")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number")

    return parser


def run_cli(
    argv: Sequence[str] | None = None,
    emit_stdout: bool = True,
) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = str(args.command)

    orchestrator = TeaRoastOrchestrator(db_path=str(args.db))
    try:
        if cmd in ("demo", "run"):
            payload = orchestrator.run_demo()
            if emit_stdout:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            return (0 if payload.get("parity_passed") else 2), payload

        if cmd == "lot-demo":
            payload = orchestrator.run_lot_scenario()
            if emit_stdout:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            equiv = payload.get("split_order_equivalence", {})
            ok = bool(equiv.get("passed"))
            releases = payload.get("mixed_submission", {}).get("lot_releases", [])
            ok = ok and any(
                lot.get("harvest_lot") == "LOT-NOON-SUN" and lot.get("released")
                for lot in releases
            )
            return (0 if ok else 2), payload

        if cmd == "bench":
            payload = orchestrator.run_benchmark(
                items_total=int(args.items),
                batches=int(args.batches),
            )
            if emit_stdout:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0, payload

        if cmd in ("fault-replay", "fuzz"):
            payload = orchestrator.run_fault_replay()
            if emit_stdout:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            ok = (
                bool(payload.get("parity_passed"))
                and bool(payload.get("idempotent_replay_verified"))
                and bool(payload.get("late_retraction_applied"))
                and bool(payload.get("optimistic_lock_conflict_caught"))
            )
            return (0 if ok else 2), payload

        if cmd == "serve":
            server = create_server(str(args.host), int(args.port), orchestrator)
            actual_host, actual_port = server.server_address[:2]
            info = {
                "status": "listening",
                "host": actual_host,
                "port": actual_port,
                "db": str(args.db),
            }
            if emit_stdout:
                print(json.dumps(info, ensure_ascii=False), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0, info

        raise ValueError(f"Unsupported command: {cmd}")
    finally:
        orchestrator.close()


def main(argv: Sequence[str] | None = None) -> int:
    code, _ = run_cli(argv=argv, emit_stdout=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

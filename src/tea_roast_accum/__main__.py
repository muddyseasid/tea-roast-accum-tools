"""Module entry point for `python3 -m tea_roast_accum`."""

from __future__ import annotations

import json
import os
import sys
from typing import Sequence

from tea_roast_accum.cli import main as cli_main

DEFAULT_SUBCOMMAND = "demo"


def resolve_entry_args(argv: Sequence[str] | None = None) -> list[str]:
    """Resolve CLI arguments with optional environment DB override."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        raw = [DEFAULT_SUBCOMMAND]
    env_db = os.environ.get("TEA_ROAST_DB", "").strip()
    if env_db and "--db" not in raw:
        return ["--db", env_db, *raw]
    return raw


def dispatch_module_entry(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and format unexpected failures as structured JSON."""
    effective_args = resolve_entry_args(argv)
    try:
        return cli_main(effective_args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
        sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return 1


def run_and_exit(argv: Sequence[str] | None = None) -> None:
    """Run entry dispatcher and exit with its integer status code."""
    code = dispatch_module_entry(argv)
    raise SystemExit(code)


if __name__ == "__main__":
    run_and_exit()

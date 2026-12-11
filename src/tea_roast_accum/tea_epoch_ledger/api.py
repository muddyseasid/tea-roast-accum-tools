from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from .types import (
    DrumCommitRecord,
    EpochConflictError,
    FermSnapshotRecord,
    LedgerStateError,
    RollbackOutcome,
    RuleEpochConfig,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tea_rule_epochs (
    rule_epoch INTEGER PRIMARY KEY,
    recipe_name TEXT NOT NULL,
    variance_floor REAL NOT NULL,
    scale_clip REAL NOT NULL,
    grad_clip_norm REAL NOT NULL,
    decay_rate REAL NOT NULL,
    drift_threshold REAL NOT NULL,
    weight_temp REAL NOT NULL,
    created_at_ms INTEGER NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS drum_commits (
    batch_key TEXT PRIMARY KEY,
    rule_epoch INTEGER NOT NULL,
    payload_digest TEXT NOT NULL,
    merged_digest TEXT NOT NULL,
    active_count INTEGER NOT NULL,
    masked_count INTEGER NOT NULL,
    future_count INTEGER NOT NULL,
    retracted INTEGER NOT NULL DEFAULT 0,
    committed_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ferm_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_epoch INTEGER NOT NULL,
    batch_key TEXT NOT NULL,
    active_count INTEGER NOT NULL,
    ox_mean REAL NOT NULL,
    grad_norm REAL NOT NULL,
    drift_status TEXT NOT NULL,
    quarantined_drums_json TEXT NOT NULL,
    watermark_ms INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL
);
"""

_INSERT_EPOCH_SQL = (
    "INSERT INTO tea_rule_epochs (rule_epoch, recipe_name, variance_floor, scale_clip, "
    "grad_clip_norm, decay_rate, drift_threshold, weight_temp, created_at_ms, is_active, note) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class TeaEpochLedger:
    """SQLite WAL ledger for tea fixation rule epochs, drum commits, and snapshots."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._bootstrap_schema()

    def _bootstrap_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_SQL)
            with self._immediate_tx() as cur:
                if int(cur.execute("SELECT COUNT(*) AS cnt FROM tea_rule_epochs").fetchone()["cnt"]) == 0:
                    cur.execute(
                        _INSERT_EPOCH_SQL,
                        (1, "spring-green-v1", 1e-9, 8.0, 2.5, 0.95, 1.85, 1.0, _now_ms(), "initial epoch"),
                    )

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_epoch(row: sqlite3.Row) -> RuleEpochConfig:
        return RuleEpochConfig(
            rule_epoch=int(row["rule_epoch"]), recipe_name=str(row["recipe_name"]),
            variance_floor=float(row["variance_floor"]), scale_clip=float(row["scale_clip"]),
            grad_clip_norm=float(row["grad_clip_norm"]), decay_rate=float(row["decay_rate"]),
            drift_threshold=float(row["drift_threshold"]), weight_temp=float(row["weight_temp"]),
            created_at_ms=int(row["created_at_ms"]), is_active=bool(row["is_active"]), note=str(row["note"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> DrumCommitRecord:
        return DrumCommitRecord(
            batch_key=str(row["batch_key"]), rule_epoch=int(row["rule_epoch"]),
            payload_digest=str(row["payload_digest"]), merged_digest=str(row["merged_digest"]),
            active_count=int(row["active_count"]), masked_count=int(row["masked_count"]),
            future_count=int(row["future_count"]), retracted=bool(row["retracted"]),
            committed_at_ms=int(row["committed_at_ms"]),
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> FermSnapshotRecord:
        drums = tuple(str(x) for x in json.loads(str(row["quarantined_drums_json"])))
        return FermSnapshotRecord(
            snapshot_id=int(row["snapshot_id"]), rule_epoch=int(row["rule_epoch"]),
            batch_key=str(row["batch_key"]), active_count=int(row["active_count"]),
            ox_mean=float(row["ox_mean"]), grad_norm=float(row["grad_norm"]),
            drift_status=str(row["drift_status"]), quarantined_drums=drums,
            watermark_ms=int(row["watermark_ms"]), created_at_ms=int(row["created_at_ms"]),
        )

    def get_active_epoch(self) -> RuleEpochConfig:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tea_rule_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise LedgerStateError("No active rule epoch registered in tea_rule_epochs")
            return self._row_to_epoch(row)

    def list_epochs(self) -> list[RuleEpochConfig]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tea_rule_epochs ORDER BY rule_epoch ASC").fetchall()
            return [self._row_to_epoch(r) for r in rows]

    def register_epoch(
        self, expected_epoch: int, recipe_name: str, variance_floor: float = 1e-9,
        scale_clip: float = 8.0, grad_clip_norm: float = 2.5, decay_rate: float = 0.95,
        drift_threshold: float = 1.85, weight_temp: float = 1.0, note: str = "",
    ) -> RuleEpochConfig:
        """Create and activate a new rule epoch guarded by BEGIN IMMEDIATE optimistic lock."""
        with self._immediate_tx() as cur:
            active_row = cur.execute("SELECT rule_epoch FROM tea_rule_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None or int(active_row["rule_epoch"]) != int(expected_epoch):
                actual = None if active_row is None else int(active_row["rule_epoch"])
                raise EpochConflictError(f"Optimistic lock failed: expected epoch {expected_epoch}, found {actual}")
            next_epoch = int(cur.execute("SELECT MAX(rule_epoch) AS mx FROM tea_rule_epochs").fetchone()["mx"]) + 1
            cur.execute("UPDATE tea_rule_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute(
                _INSERT_EPOCH_SQL,
                (
                    next_epoch, recipe_name, float(variance_floor), float(scale_clip),
                    float(grad_clip_norm), float(decay_rate), float(drift_threshold),
                    float(weight_temp), _now_ms(), note,
                ),
            )
            row = cur.execute("SELECT * FROM tea_rule_epochs WHERE rule_epoch = ?", (next_epoch,)).fetchone()
            return self._row_to_epoch(row)

    def rollback_to_epoch(
        self, expected_epoch: int, target_epoch: int, reason: str = "operator-rollback"
    ) -> RollbackOutcome:
        """Switch active epoch to a previously registered epoch with optimistic lock."""
        with self._immediate_tx() as cur:
            active_row = cur.execute("SELECT rule_epoch FROM tea_rule_epochs WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None or int(active_row["rule_epoch"]) != int(expected_epoch):
                actual = None if active_row is None else int(active_row["rule_epoch"])
                raise EpochConflictError(f"Rollback lock conflict: expected epoch {expected_epoch}, found {actual}")
            target_row = cur.execute("SELECT * FROM tea_rule_epochs WHERE rule_epoch = ?", (int(target_epoch),)).fetchone()
            if target_row is None:
                raise LedgerStateError(f"Target rule_epoch {target_epoch} does not exist")
            cur.execute("UPDATE tea_rule_epochs SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE tea_rule_epochs SET is_active = 1 WHERE rule_epoch = ?", (int(target_epoch),))
            all_rows = cur.execute("SELECT rule_epoch FROM tea_rule_epochs ORDER BY rule_epoch ASC").fetchall()
            isolated = tuple(int(r["rule_epoch"]) for r in all_rows if int(r["rule_epoch"]) != int(target_epoch))
            updated = cur.execute("SELECT * FROM tea_rule_epochs WHERE rule_epoch = ?", (int(target_epoch),)).fetchone()
            return RollbackOutcome(
                previous_epoch=int(expected_epoch), active_epoch=int(target_epoch),
                isolated_epochs=isolated, reason=reason, config=self._row_to_epoch(updated),
            )

    def find_commit(self, batch_key: str) -> DrumCommitRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM drum_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return None if row is None else self._row_to_commit(row)

    def record_commit(
        self, batch_key: str, rule_epoch: int, payload_digest: str, merged_digest: str,
        active_count: int, masked_count: int, future_count: int,
    ) -> tuple[DrumCommitRecord, bool]:
        """Idempotently record a batch commit; returns (record, was_replayed)."""
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM drum_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                return self._row_to_commit(existing), True
            cur.execute(
                "INSERT INTO drum_commits (batch_key, rule_epoch, payload_digest, merged_digest, "
                "active_count, masked_count, future_count, retracted, committed_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (batch_key, int(rule_epoch), payload_digest, merged_digest, int(active_count), int(masked_count), int(future_count), _now_ms()),
            )
            row = cur.execute("SELECT * FROM drum_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_commit(row), False

    def mark_retracted(self, batch_key: str) -> bool:
        """Idempotently mark a previously committed batch as retracted."""
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT retracted FROM drum_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None or bool(row["retracted"]):
                return False
            cur.execute("UPDATE drum_commits SET retracted = 1 WHERE batch_key = ?", (batch_key,))
            return True

    def record_snapshot(
        self, rule_epoch: int, batch_key: str, active_count: int, ox_mean: float,
        grad_norm: float, drift_status: str, quarantined_drums: Sequence[str], watermark_ms: int,
    ) -> FermSnapshotRecord:
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT INTO ferm_snapshots (rule_epoch, batch_key, active_count, ox_mean, grad_norm, "
                "drift_status, quarantined_drums_json, watermark_ms, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (int(rule_epoch), batch_key, int(active_count), float(ox_mean), float(grad_norm),
                 drift_status, json.dumps(sorted(set(quarantined_drums))), int(watermark_ms), _now_ms()),
            )
            row = cur.execute("SELECT * FROM ferm_snapshots WHERE snapshot_id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_snapshot(row)

    def list_commits(self, limit: int = 25) -> list[DrumCommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM drum_commits ORDER BY committed_at_ms DESC, batch_key DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_snapshots(self, limit: int = 25) -> list[FermSnapshotRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM ferm_snapshots ORDER BY snapshot_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            active = self.get_active_epoch()
            c_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM drum_commits").fetchone()["c"])
            r_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM drum_commits WHERE retracted = 1").fetchone()["c"])
            s_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM ferm_snapshots").fetchone()["c"])
            return {
                "active_epoch": active.rule_epoch, "recipe_name": active.recipe_name,
                "commit_count": c_cnt, "retracted_count": r_cnt, "snapshot_count": s_cnt,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> TeaEpochLedger:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

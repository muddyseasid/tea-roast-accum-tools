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
CREATE TABLE IF NOT EXISTS tea_sample_store (
    rule_epoch INTEGER NOT NULL,
    canonical_key TEXT NOT NULL,
    batch_key TEXT NOT NULL,
    harvest_lot TEXT NOT NULL,
    drum_id TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    active INTEGER NOT NULL,
    mask_reason TEXT NOT NULL DEFAULT 'valid',
    payload_json TEXT NOT NULL,
    PRIMARY KEY (rule_epoch, canonical_key)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS batch_sample_index (
    batch_key TEXT NOT NULL,
    rule_epoch INTEGER NOT NULL,
    canonical_key TEXT NOT NULL,
    harvest_lot TEXT NOT NULL,
    PRIMARY KEY (batch_key, canonical_key)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS batch_release_records (
    batch_key TEXT PRIMARY KEY,
    rule_epoch INTEGER NOT NULL,
    result_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lot_release_state (
    rule_epoch INTEGER NOT NULL,
    harvest_lot TEXT NOT NULL,
    batch_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    PRIMARY KEY (rule_epoch, harvest_lot)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS service_meta (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL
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

    # ------------------------------------------------------------------
    # Lot-centric sample store, release envelopes, and service metadata
    # ------------------------------------------------------------------

    def store_batch_samples(self, rows: Sequence[dict[str, Any]]) -> None:
        """Persist every classified sample of a batch and its batch->key index.

        Canonical keys are unique per rule epoch; duplicate deliveries keep the
        first stored row while every batch still owns an index entry so that
        retraction can use reference counting across overlapping batches.
        """
        if not rows:
            return
        sample_params = [
            (
                int(r["rule_epoch"]),
                str(r["canonical_key"]),
                str(r["batch_key"]),
                str(r["harvest_lot"]),
                str(r["drum_id"]),
                int(r["ts_ms"]),
                1 if bool(r["active"]) else 0,
                str(r.get("mask_reason", "valid")),
                str(r["payload_json"]),
            )
            for r in rows
        ]
        index_params = [
            (str(r["batch_key"]), int(r["rule_epoch"]), str(r["canonical_key"]), str(r["harvest_lot"]))
            for r in rows
        ]
        with self._immediate_tx() as cur:
            cur.executemany(
                "INSERT OR IGNORE INTO tea_sample_store (rule_epoch, canonical_key, batch_key, "
                "harvest_lot, drum_id, ts_ms, active, mask_reason, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                sample_params,
            )
            cur.executemany(
                "INSERT OR IGNORE INTO batch_sample_index (batch_key, rule_epoch, canonical_key, harvest_lot) "
                "VALUES (?, ?, ?, ?)",
                index_params,
            )

    def retract_batch_samples(self, batch_key: str) -> dict[str, Any]:
        """Remove a retracted batch's index entries and unreferenced sample rows.

        Returns the canonical keys and harvest lots that were affected so the
        caller can recompute lot-local fermentation releases.
        """
        with self._immediate_tx() as cur:
            index_rows = cur.execute(
                "SELECT canonical_key, harvest_lot FROM batch_sample_index WHERE batch_key = ?",
                (str(batch_key),),
            ).fetchall()
            keys = [str(r["canonical_key"]) for r in index_rows]
            lots = sorted({str(r["harvest_lot"]) for r in index_rows})
            cur.execute("DELETE FROM batch_sample_index WHERE batch_key = ?", (str(batch_key),))
            removed_keys: list[str] = []
            for key in keys:
                remaining = cur.execute(
                    "SELECT COUNT(*) AS cnt FROM batch_sample_index WHERE canonical_key = ?", (key,)
                ).fetchone()["cnt"]
                if int(remaining) == 0:
                    cur.execute("DELETE FROM tea_sample_store WHERE canonical_key = ?", (key,))
                    removed_keys.append(key)
            return {"batch_key": str(batch_key), "keys": keys, "removed_keys": removed_keys, "lots": lots}

    def load_lot_sample_payloads(self, rule_epoch: int, harvest_lot: str) -> list[dict[str, Any]]:
        """Load all stored sample payloads for one lot in canonical key order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json, active, mask_reason FROM tea_sample_store "
                "WHERE rule_epoch = ? AND harvest_lot = ? ORDER BY canonical_key ASC",
                (int(rule_epoch), str(harvest_lot)),
            ).fetchall()
            return [
                {
                    "payload": json.loads(str(r["payload_json"])),
                    "active": bool(int(r["active"])),
                    "mask_reason": str(r["mask_reason"]),
                }
                for r in rows
            ]

    def list_lot_sample_counts(self, rule_epoch: int) -> dict[str, dict[str, int]]:
        """Return per-lot stored sample counts grouped by active/masked/future."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT harvest_lot, active, mask_reason, COUNT(*) AS cnt "
                "FROM tea_sample_store WHERE rule_epoch = ? GROUP BY harvest_lot, active, mask_reason",
                (int(rule_epoch),),
            ).fetchall()
        counts: dict[str, dict[str, int]] = {}
        for row in rows:
            lot = str(row["harvest_lot"])
            bucket = counts.setdefault(lot, {"active": 0, "masked": 0, "future": 0})
            reason = str(row["mask_reason"])
            cnt = int(row["cnt"])
            if int(row["active"]) == 1:
                bucket["active"] += cnt
            elif reason == "future_watermark":
                bucket["future"] += cnt
            else:
                bucket["masked"] += cnt
        return counts

    def put_batch_release(self, batch_key: str, rule_epoch: int, result_json: str) -> bool:
        """Persist the authoritative lot-release envelope for a batch key.

        Returns True when this call stored the envelope; False when an identical
        key already had one (concurrent/restart retry wins the first writer).
        """
        with self._immediate_tx() as cur:
            existing = cur.execute(
                "SELECT batch_key FROM batch_release_records WHERE batch_key = ?", (str(batch_key),)
            ).fetchone()
            if existing is not None:
                return False
            cur.execute(
                "INSERT INTO batch_release_records (batch_key, rule_epoch, result_json, created_at_ms) "
                "VALUES (?, ?, ?, ?)",
                (str(batch_key), int(rule_epoch), result_json, _now_ms()),
            )
            return True

    def get_batch_release(self, batch_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json FROM batch_release_records WHERE batch_key = ?", (str(batch_key),)
            ).fetchone()
            return None if row is None else json.loads(str(row["result_json"]))

    def upsert_lot_release(self, rule_epoch: int, harvest_lot: str, batch_key: str, payload_json: str) -> None:
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT INTO lot_release_state (rule_epoch, harvest_lot, batch_key, payload_json, updated_at_ms) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_epoch, harvest_lot) DO UPDATE SET batch_key=excluded.batch_key, "
                "payload_json=excluded.payload_json, updated_at_ms=excluded.updated_at_ms",
                (int(rule_epoch), str(harvest_lot), str(batch_key), payload_json, _now_ms()),
            )

    def list_lot_releases(self, rule_epoch: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM lot_release_state WHERE rule_epoch = ? ORDER BY harvest_lot ASC",
                (int(rule_epoch),),
            ).fetchall()
            return [json.loads(str(r["payload_json"])) for r in rows]

    def delete_lot_release(self, rule_epoch: int, harvest_lot: str) -> None:
        with self._immediate_tx() as cur:
            cur.execute(
                "DELETE FROM lot_release_state WHERE rule_epoch = ? AND harvest_lot = ?",
                (int(rule_epoch), str(harvest_lot)),
            )

    def set_meta(self, key: str, value: str) -> None:
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT INTO service_meta (meta_key, meta_value) VALUES (?, ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value=excluded.meta_value",
                (str(key), str(value)),
            )

    def set_meta_many(self, items: dict[str, str]) -> None:
        if not items:
            return
        params = [(str(k), str(v)) for k, v in items.items()]
        with self._immediate_tx() as cur:
            cur.executemany(
                "INSERT INTO service_meta (meta_key, meta_value) VALUES (?, ?) "
                "ON CONFLICT(meta_key) DO UPDATE SET meta_value=excluded.meta_value",
                params,
            )

    def upsert_lot_releases_many(self, rows: Sequence[tuple[int, str, str, str]]) -> None:
        """Batch upsert (epoch, lot, batch_key, payload_json) release rows."""
        if not rows:
            return
        now = _now_ms()
        with self._immediate_tx() as cur:
            cur.executemany(
                "INSERT INTO lot_release_state (rule_epoch, harvest_lot, batch_key, payload_json, updated_at_ms) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_epoch, harvest_lot) DO UPDATE SET batch_key=excluded.batch_key, "
                "payload_json=excluded.payload_json, updated_at_ms=excluded.updated_at_ms",
                [(int(ep), str(lot), str(batch_key), str(payload), now) for ep, lot, batch_key, payload in rows],
            )

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT meta_value FROM service_meta WHERE meta_key = ?", (str(key),)).fetchone()
            return default if row is None else str(row["meta_value"])

    def all_meta(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT meta_key, meta_value FROM service_meta").fetchall()
            return {str(r["meta_key"]): str(r["meta_value"]) for r in rows}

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

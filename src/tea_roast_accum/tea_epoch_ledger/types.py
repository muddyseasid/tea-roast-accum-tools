from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class EpochConflictError(RuntimeError):
    """Raised when an optimistic-lock check on tea_rule_epochs detects concurrent change."""


class LedgerStateError(RuntimeError):
    """Raised when requested target epoch or ledger state is invalid."""


@dataclass(frozen=True)
class RuleEpochConfig:
    """Versioned tea fixation and rolling rule parameters propagated across pipeline stages."""

    rule_epoch: int
    recipe_name: str
    variance_floor: float
    scale_clip: float
    grad_clip_norm: float
    decay_rate: float
    drift_threshold: float
    weight_temp: float
    created_at_ms: int
    is_active: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "recipe_name": self.recipe_name,
            "variance_floor": self.variance_floor,
            "scale_clip": self.scale_clip,
            "grad_clip_norm": self.grad_clip_norm,
            "decay_rate": self.decay_rate,
            "drift_threshold": self.drift_threshold,
            "weight_temp": self.weight_temp,
            "created_at_ms": self.created_at_ms,
            "is_active": self.is_active,
            "note": self.note,
        }


@dataclass(frozen=True)
class DrumCommitRecord:
    """Idempotent batch commit audit row stored in drum_commits."""

    batch_key: str
    rule_epoch: int
    payload_digest: str
    merged_digest: str
    active_count: int
    masked_count: int
    future_count: int
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "rule_epoch": self.rule_epoch,
            "payload_digest": self.payload_digest,
            "merged_digest": self.merged_digest,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_count": self.future_count,
            "retracted": self.retracted,
            "committed_at_ms": self.committed_at_ms,
        }


@dataclass(frozen=True)
class FermSnapshotRecord:
    """Persisted fermentation checkpoint stored in ferm_snapshots."""

    snapshot_id: int
    rule_epoch: int
    batch_key: str
    active_count: int
    ox_mean: float
    grad_norm: float
    drift_status: str
    quarantined_drums: tuple[str, ...]
    watermark_ms: int
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "rule_epoch": self.rule_epoch,
            "batch_key": self.batch_key,
            "active_count": self.active_count,
            "ox_mean": self.ox_mean,
            "grad_norm": self.grad_norm,
            "drift_status": self.drift_status,
            "quarantined_drums": list(self.quarantined_drums),
            "watermark_ms": self.watermark_ms,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of switching or rolling back the active rule epoch."""

    previous_epoch: int
    active_epoch: int
    isolated_epochs: tuple[int, ...]
    reason: str
    config: RuleEpochConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_epoch": self.previous_epoch,
            "active_epoch": self.active_epoch,
            "isolated_epochs": list(self.isolated_epochs),
            "reason": self.reason,
            "config": self.config.to_dict(),
        }

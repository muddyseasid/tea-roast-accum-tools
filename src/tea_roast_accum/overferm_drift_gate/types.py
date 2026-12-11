from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class DriftVerdictStatus(str, Enum):
    """Batch-level tea fermentation drift verdict."""

    EMPTY = "empty"
    NOMINAL = "nominal"
    WATCH = "watch"
    PARTIAL_QUARANTINE = "partial_quarantine"
    OVERFERM_HALT = "overferm_halt"


@dataclass(frozen=True)
class DrumDriftAssessment:
    """Per-drum reddening and stuffy-yellowing drift diagnostic."""

    drum_id: str
    active_count: int
    ferm_energy_mean: float
    ferm_energy_std: float
    mean_grad_mag: float
    drift_score: float
    weight: float
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "drum_id": self.drum_id,
            "active_count": self.active_count,
            "ferm_energy_mean": self.ferm_energy_mean,
            "ferm_energy_std": self.ferm_energy_std,
            "mean_grad_mag": self.mean_grad_mag,
            "drift_score": self.drift_score,
            "weight": self.weight,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class OverfermBatchVerdict:
    """Batch-wide over-fermentation verdict with isolated drums and safe weights."""

    rule_epoch: int
    status: DriftVerdictStatus
    drift_threshold: float
    weighted_drift_score: float
    weighted_ox_mean: float
    grad_clipped_norm: float
    healthy_drums: tuple[str, ...]
    quarantined_drums: tuple[str, ...]
    assessments: tuple[DrumDriftAssessment, ...]
    reconcile_chain_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "status": self.status.value,
            "drift_threshold": self.drift_threshold,
            "weighted_drift_score": self.weighted_drift_score,
            "weighted_ox_mean": self.weighted_ox_mean,
            "grad_clipped_norm": self.grad_clipped_norm,
            "healthy_drums": list(self.healthy_drums),
            "quarantined_drums": list(self.quarantined_drums),
            "assessments": [item.to_dict() for item in self.assessments],
            "reconcile_chain_digest": self.reconcile_chain_digest,
        }

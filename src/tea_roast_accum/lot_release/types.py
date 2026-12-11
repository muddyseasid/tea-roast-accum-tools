"""Lot-centric fermentation release and drum packing decision contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tea_roast_accum.drum_batch_merge.types import MergedDrumState


class LotReleaseStatus(str):
    """Authoritative per-harvest-lot release state."""

    RELEASED = "released"
    WATCH = "watch"
    BLOCKED = "blocked"


class PackingMode(str):
    """System-arranged drum packing mode for released harvest lots."""

    MIXED = "mixed"
    SEPARATE = "separate"


@dataclass(frozen=True)
class LotReleaseAssessment:
    """Whole-lot-equivalent fermentation degree and release decision.

    The numeric chain is exactly the single-lot standalone pipeline
    (canonical intake -> lot-local shifted profile -> integer reduction ->
    drift gate), so splitting the lot across shards, reordering arrivals, or
    co-loading it with other lots on the same drum cannot change the degree.
    """

    rule_epoch: int
    harvest_lot: str
    active_count: int
    masked_count: int
    future_count: int
    threshold: float
    fermentation_degree: float
    ferm_energy_mean: float
    ferm_energy_std: float
    mean_grad_mag: float
    drift_score: float
    gate_status: str
    release_status: str
    released: bool
    reason: str
    drum_ids: tuple[str, ...]
    quarantined_drums: tuple[str, ...]
    drum_assessments: tuple[dict[str, Any], ...]
    numeric_digest: str
    evaluated_at_ms: int
    lot_state: MergedDrumState | None = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "harvest_lot": self.harvest_lot,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_count": self.future_count,
            "excluded_count": self.masked_count + self.future_count,
            "threshold": self.threshold,
            # Primary contract fields: 发酵度 / drift score.
            "fermentation_degree": self.fermentation_degree,
            "fermentation": self.fermentation_degree,
            "ferm_degree": self.fermentation_degree,
            "degree": self.fermentation_degree,
            "drift_score": self.drift_score,
            "ferm_energy_mean": self.ferm_energy_mean,
            "ferm_energy_std": self.ferm_energy_std,
            "mean_grad_mag": self.mean_grad_mag,
            "gate_status": self.gate_status,
            "verdict_status": self.gate_status,
            "release_status": self.release_status,
            "status": self.release_status,
            "released": self.released,
            "is_released": self.released,
            "release": "released" if self.released else "blocked",
            "decision": "release" if self.released else "hold",
            "reason": self.reason,
            "reasons": [self.reason],
            "drum_ids": list(self.drum_ids),
            "quarantined_drums": list(self.quarantined_drums),
            "drum_assessments": list(self.drum_assessments),
            "numeric_digest": self.numeric_digest,
            "evaluated_at_ms": self.evaluated_at_ms,
        }


@dataclass(frozen=True)
class DrumAssignment:
    """One lot's arranged drum placement and downstream action."""

    harvest_lot: str
    release_status: str
    released: bool
    drum_id: str | None
    mode: str | None
    action: str
    fermentation_degree: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "harvest_lot": self.harvest_lot,
            "release_status": self.release_status,
            "released": self.released,
            "drum_id": self.drum_id,
            "assigned_drum": self.drum_id,
            "mode": self.mode,
            "action": self.action,
            "fermentation_degree": self.fermentation_degree,
            "reasons": list(self.reasons),
            "reason": "; ".join(self.reasons),
        }


@dataclass(frozen=True)
class PackingPlan:
    """System arrangement of lots onto drums with explicit tradeoff rationale."""

    policy: str
    resolved_mode: str
    available_drums: tuple[str, ...]
    available_drum_count: int | None
    max_lots_per_drum: int | None
    released_lots: tuple[str, ...]
    blocked_lots: tuple[str, ...]
    assignments: tuple[DrumAssignment, ...]
    drum_groups: tuple[dict[str, Any], ...]
    drums_used: int
    drums_required_mixed: int
    drums_required_separate: int
    mixed_bundle_scores: dict[str, float]
    reason_codes: tuple[str, ...]
    explanation: str
    tradeoff: dict[str, Any]
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "packing_policy": self.policy,
            "resolved_mode": self.resolved_mode,
            "mode": self.resolved_mode,
            "available_drums": list(self.available_drums),
            "available_drum_count": self.available_drum_count,
            "drum_count": self.available_drum_count,
            "max_lots_per_drum": self.max_lots_per_drum,
            "released_lots": list(self.released_lots),
            "released_lot_count": len(self.released_lots),
            "blocked_lots": list(self.blocked_lots),
            "blocked_lot_count": len(self.blocked_lots),
            "assignments": [a.to_dict() for a in self.assignments],
            "drum_groups": list(self.drum_groups),
            "drums_used": self.drums_used,
            "drums_required_mixed": self.drums_required_mixed,
            "drums_required_separate": self.drums_required_separate,
            "mixed_bundle_scores": dict(self.mixed_bundle_scores),
            "reason_codes": list(self.reason_codes),
            "reasons": list(self.reason_codes),
            "reason": self.explanation,
            "explanation": self.explanation,
            "tradeoff": self.tradeoff,
            "created_at_ms": self.created_at_ms,
        }

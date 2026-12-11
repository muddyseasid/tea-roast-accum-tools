from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tea_roast_accum.leaf_trough_intake.types import CanonicalKey

MICRO_SCALE: int = 10**8
MICRO_SCALE_SQ: int = MICRO_SCALE * MICRO_SCALE
HASH_MODULUS: int = 1 << 256


@dataclass(frozen=True)
class DrumMicroBucket:
    """Exact integer micro-unit (10**8) accumulator for a single fixation drum."""

    drum_id: str
    active_count: int = 0
    masked_count: int = 0
    ox_sum_micro: int = 0
    scaled_ox_sum_micro: int = 0
    scaled_moist_sum_micro: int = 0
    scaled_temp_sum_micro: int = 0
    scaled_press_sum_micro: int = 0
    grad_ox_sum_micro: int = 0
    grad_press_sum_micro: int = 0
    ferm_energy_sum_micro: int = 0
    ferm_energy_sq_sum_micro2: int = 0
    key_ring_sum: int = 0
    first_key: CanonicalKey | None = None
    last_key: CanonicalKey | None = None

    def ox_mean(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return self.ox_sum_micro / (self.active_count * MICRO_SCALE)

    def ferm_energy_mean(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return self.ferm_energy_sum_micro / (self.active_count * MICRO_SCALE)

    def ferm_energy_var(self) -> float:
        if self.active_count <= 1:
            return 0.0
        n = self.active_count
        mean_sq_num = self.ferm_energy_sum_micro * self.ferm_energy_sum_micro
        raw_num = n * self.ferm_energy_sq_sum_micro2 - mean_sq_num
        if raw_num <= 0:
            return 0.0
        return raw_num / (n * n * MICRO_SCALE_SQ)

    def grad_ox_total(self) -> float:
        return self.grad_ox_sum_micro / MICRO_SCALE

    def grad_press_total(self) -> float:
        return self.grad_press_sum_micro / MICRO_SCALE

    def to_dict(self) -> dict[str, Any]:
        return {
            "drum_id": self.drum_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "ox_mean": self.ox_mean(),
            "ferm_energy_mean": self.ferm_energy_mean(),
            "ferm_energy_var": self.ferm_energy_var(),
            "grad_ox_total": self.grad_ox_total(),
            "grad_press_total": self.grad_press_total(),
        }


@dataclass(frozen=True)
class MergedDrumState:
    """Canonical multi-drum merged reduction state under an active rule epoch."""

    rule_epoch: int
    packing_policy: str
    drum_buckets: dict[str, DrumMicroBucket]
    retracted_keys: frozenset[str]
    numeric_digest: str

    @property
    def total_active(self) -> int:
        return sum(b.active_count for b in self.drum_buckets.values())

    @property
    def total_masked(self) -> int:
        return sum(b.masked_count for b in self.drum_buckets.values())

    def global_ox_mean(self) -> float:
        total = self.total_active
        if total <= 0:
            return 0.0
        ox_sum = sum(b.ox_sum_micro for b in self.drum_buckets.values())
        return ox_sum / (total * MICRO_SCALE)

    def global_grad_vector(self) -> tuple[float, float]:
        g_ox = sum(b.grad_ox_sum_micro for b in self.drum_buckets.values())
        g_pr = sum(b.grad_press_sum_micro for b in self.drum_buckets.values())
        return (g_ox / MICRO_SCALE, g_pr / MICRO_SCALE)

    def global_ferm_energy_mean(self) -> float:
        total = self.total_active
        if total <= 0:
            return 0.0
        fe_sum = sum(b.ferm_energy_sum_micro for b in self.drum_buckets.values())
        return fe_sum / (total * MICRO_SCALE)

    def to_dict(self) -> dict[str, Any]:
        g_ox, g_pr = self.global_grad_vector()
        return {
            "rule_epoch": self.rule_epoch,
            "packing_policy": self.packing_policy,
            "total_active": self.total_active,
            "total_masked": self.total_masked,
            "global_ox_mean": self.global_ox_mean(),
            "global_ferm_energy_mean": self.global_ferm_energy_mean(),
            "global_grad_ox": g_ox,
            "global_grad_press": g_pr,
            "retracted_keys": sorted(self.retracted_keys),
            "numeric_digest": self.numeric_digest,
            "drums": {k: v.to_dict() for k, v in sorted(self.drum_buckets.items())},
        }


@dataclass(frozen=True)
class BatchMergeDelta:
    """Reversible exact micro-unit delta produced by a single committed batch."""

    batch_key: str
    rule_epoch: int
    state: MergedDrumState

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RegimeSnapshot:
    """Numeric summary captured for one batching or permutation regime."""

    regime: str
    active_count: int
    global_ox_mean: float
    global_ferm_energy_mean: float
    grad_ox: float
    grad_press: float
    decayed_grad_ox: float
    decayed_grad_press: float
    weighted_drift_score: float
    numeric_digest: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "active_count": self.active_count,
            "global_ox_mean": self.global_ox_mean,
            "global_ferm_energy_mean": self.global_ferm_energy_mean,
            "grad_ox": self.grad_ox,
            "grad_press": self.grad_press,
            "decayed_grad_ox": self.decayed_grad_ox,
            "decayed_grad_press": self.decayed_grad_press,
            "weighted_drift_score": self.weighted_drift_score,
            "numeric_digest": self.numeric_digest,
            "status": self.status,
        }


@dataclass(frozen=True)
class FiveRegimeParityReport:
    """Parity report verifying single, micro, full, shuffled, and sharded equivalence."""

    passed: bool
    tolerance: float
    max_abs_delta: float
    digest_all_equal: bool
    masked_zero_contribution_ok: bool
    retraction_exact_ok: bool
    regimes: dict[str, RegimeSnapshot]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_abs_delta": self.max_abs_delta,
            "digest_all_equal": self.digest_all_equal,
            "masked_zero_contribution_ok": self.masked_zero_contribution_ok,
            "retraction_exact_ok": self.retraction_exact_ok,
            "regimes": {k: v.to_dict() for k, v in sorted(self.regimes.items())},
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc O(N) memory profile."""

    items_total: int
    batches: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_bytes: int
    bytes_per_item: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items_total": self.items_total,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_bytes": self.peak_memory_bytes,
            "bytes_per_item": round(self.bytes_per_item, 2),
        }

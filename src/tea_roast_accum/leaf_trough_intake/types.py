from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

SENTINEL_VALUE: float = -9999.0
CanonicalKey = tuple[str, str, int]


class MaskReason(str, Enum):
    """Classification explaining why a leaf-drum telemetry sample is active or excluded."""

    VALID = "valid"
    PURGE_CYCLE = "purge_cycle"
    EMPTY_TROUGH = "empty_trough"
    NON_FINITE = "non_finite"
    SENTINEL_READING = "sentinel_reading"
    OUT_OF_RANGE_MOISTURE = "out_of_range_moisture"
    FUTURE_WATERMARK = "future_watermark"


@dataclass(frozen=True)
class LeafDrumSample:
    """Single sensor sample captured from a tea fixation drum and rolling press."""

    harvest_lot: str
    drum_id: str
    ts_ms: int
    ox_index: float
    moisture_pct: float
    drum_temp_c: float
    press_kpa: float
    grad_ox: float
    grad_press: float
    purge_cycle: bool = False
    empty_trough: bool = False

    def canonical_key(self) -> CanonicalKey:
        """Return deterministic ordering key (harvest_lot, drum_id, ts_ms)."""
        return (self.harvest_lot, self.drum_id, int(self.ts_ms))

    def to_dict(self) -> dict[str, Any]:
        return {
            "harvest_lot": self.harvest_lot,
            "drum_id": self.drum_id,
            "ts_ms": self.ts_ms,
            "ox_index": self.ox_index,
            "moisture_pct": self.moisture_pct,
            "drum_temp_c": self.drum_temp_c,
            "press_kpa": self.press_kpa,
            "grad_ox": self.grad_ox,
            "grad_press": self.grad_press,
            "purge_cycle": self.purge_cycle,
            "empty_trough": self.empty_trough,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LeafDrumSample:
        return cls(
            harvest_lot=str(payload["harvest_lot"]),
            drum_id=str(payload["drum_id"]),
            ts_ms=int(payload["ts_ms"]),
            ox_index=float(payload["ox_index"]),
            moisture_pct=float(payload["moisture_pct"]),
            drum_temp_c=float(payload["drum_temp_c"]),
            press_kpa=float(payload["press_kpa"]),
            grad_ox=float(payload.get("grad_ox", 0.0)),
            grad_press=float(payload.get("grad_press", 0.0)),
            purge_cycle=bool(payload.get("purge_cycle", False)),
            empty_trough=bool(payload.get("empty_trough", False)),
        )


@dataclass(frozen=True)
class SanitizedLeafRecord:
    """Intake-classified tea sample with causal watermark and mask metadata."""

    sample: LeafDrumSample
    active: bool
    mask_reason: MaskReason
    canonical_key: CanonicalKey


@dataclass(frozen=True)
class IntakeBatchResult:
    """Result of causal filtering, mask tagging, and canonical sorting on a batch."""

    watermark_ms: int
    active_records: tuple[SanitizedLeafRecord, ...]
    masked_records: tuple[SanitizedLeafRecord, ...]
    future_quarantined: tuple[SanitizedLeafRecord, ...]
    drum_counts: dict[str, int]
    duplicate_keys_dropped: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "watermark_ms": self.watermark_ms,
            "active_count": len(self.active_records),
            "masked_count": len(self.masked_records),
            "future_quarantined_count": len(self.future_quarantined),
            "duplicate_keys_dropped": self.duplicate_keys_dropped,
            "drum_counts": dict(self.drum_counts),
        }

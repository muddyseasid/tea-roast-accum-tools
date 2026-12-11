from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tea_roast_accum.leaf_trough_intake.types import CanonicalKey, MaskReason


@dataclass(frozen=True)
class ChannelMomentStats:
    """Shifted-anchor channel statistics guarded against large-offset cancellation."""

    channel: str
    count: int
    anchor: float
    mean_shift: float
    mean: float
    m2: float
    variance: float
    std: float
    degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "count": self.count,
            "anchor": self.anchor,
            "mean_shift": self.mean_shift,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std": self.std,
            "degenerate": self.degenerate,
        }


@dataclass(frozen=True)
class PolyphenolScaleProfile:
    """Joint scaling profile for tea polyphenol oxidation, moisture, temperature, and pressure."""

    rule_epoch: int
    active_count: int
    variance_floor: float
    scale_clip: float
    ox_stats: ChannelMomentStats
    moisture_stats: ChannelMomentStats
    temp_stats: ChannelMomentStats
    press_stats: ChannelMomentStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "active_count": self.active_count,
            "variance_floor": self.variance_floor,
            "scale_clip": self.scale_clip,
            "ox_stats": self.ox_stats.to_dict(),
            "moisture_stats": self.moisture_stats.to_dict(),
            "temp_stats": self.temp_stats.to_dict(),
            "press_stats": self.press_stats.to_dict(),
        }


@dataclass(frozen=True)
class ScaledTeaSample:
    """Normalized tea sample ready for exact micro-unit reduction and gradient updates."""

    canonical_key: CanonicalKey
    harvest_lot: str
    drum_id: str
    ts_ms: int
    rule_epoch: int
    active: bool
    mask_reason: MaskReason
    raw_ox_index: float
    scaled_ox: float
    scaled_moisture: float
    scaled_temp: float
    scaled_press: float
    grad_ox: float
    grad_press: float
    ferm_energy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "harvest_lot": self.harvest_lot,
            "drum_id": self.drum_id,
            "ts_ms": self.ts_ms,
            "rule_epoch": self.rule_epoch,
            "active": self.active,
            "mask_reason": self.mask_reason.value,
            "scaled_ox": self.scaled_ox,
            "scaled_moisture": self.scaled_moisture,
            "scaled_temp": self.scaled_temp,
            "scaled_press": self.scaled_press,
            "grad_ox": self.grad_ox,
            "grad_press": self.grad_press,
            "ferm_energy": self.ferm_energy,
        }

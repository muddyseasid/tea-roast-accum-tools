from __future__ import annotations

import math
from typing import Sequence

from tea_roast_accum.leaf_trough_intake.types import SanitizedLeafRecord
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import ChannelMomentStats, PolyphenolScaleProfile, ScaledTeaSample


def compute_channel_stats(
    channel: str,
    values: Sequence[float],
    variance_floor: float = 1e-9,
) -> ChannelMomentStats:
    """Compute shifted-anchor centered moments with empty-bucket and zero-variance guards."""
    n = len(values)
    if n == 0:
        return ChannelMomentStats(
            channel=channel,
            count=0,
            anchor=0.0,
            mean_shift=0.0,
            mean=0.0,
            m2=0.0,
            variance=0.0,
            std=0.0,
            degenerate=True,
        )

    anchor = float(values[0])
    shifted = [float(v) - anchor for v in values]
    mean_shift = math.fsum(shifted) / float(n)
    mean_val = anchor + mean_shift

    if n == 1:
        return ChannelMomentStats(
            channel=channel,
            count=1,
            anchor=anchor,
            mean_shift=0.0,
            mean=mean_val,
            m2=0.0,
            variance=0.0,
            std=0.0,
            degenerate=True,
        )

    centered = [d - mean_shift for d in shifted]
    m2 = max(0.0, math.fsum(c * c for c in centered))
    variance = m2 / float(n)
    if variance <= float(variance_floor) or not math.isfinite(variance):
        return ChannelMomentStats(
            channel=channel,
            count=n,
            anchor=anchor,
            mean_shift=mean_shift,
            mean=mean_val,
            m2=m2,
            variance=variance if math.isfinite(variance) else 0.0,
            std=0.0,
            degenerate=True,
        )
    return ChannelMomentStats(
        channel=channel,
        count=n,
        anchor=anchor,
        mean_shift=mean_shift,
        mean=mean_val,
        m2=m2,
        variance=variance,
        std=math.sqrt(variance),
        degenerate=False,
    )


def merge_channel_stats(
    left: ChannelMomentStats,
    right: ChannelMomentStats,
    variance_floor: float = 1e-9,
) -> ChannelMomentStats:
    """Associatively combine two shifted-anchor channel summaries without losing precision."""
    if left.channel != right.channel:
        raise ValueError(f"Channel mismatch: {left.channel} vs {right.channel}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    total = left.count + right.count
    anchor_gap = right.anchor - left.anchor
    delta = anchor_gap + (right.mean_shift - left.mean_shift)
    new_shift = left.mean_shift + delta * (right.count / float(total))
    mean_val = left.anchor + new_shift
    combined_m2 = max(
        0.0,
        left.m2 + right.m2 + (delta * delta) * (left.count * right.count) / float(total),
    )
    variance = combined_m2 / float(total)
    degenerate = total <= 1 or variance <= float(variance_floor)
    return ChannelMomentStats(
        channel=left.channel,
        count=total,
        anchor=left.anchor,
        mean_shift=new_shift,
        mean=mean_val,
        m2=combined_m2,
        variance=variance,
        std=0.0 if degenerate else math.sqrt(variance),
        degenerate=degenerate,
    )


def _scale_value(raw: float, stats: ChannelMomentStats, clip: float) -> float:
    if stats.degenerate or stats.std <= 0.0:
        return 0.0
    z = ((float(raw) - stats.anchor) - stats.mean_shift) / stats.std
    if not math.isfinite(z):
        return 0.0
    if z > clip:
        return clip
    if z < -clip:
        return -clip
    return z


def fit_polyphenol_profile(
    records: Sequence[SanitizedLeafRecord],
    epoch_config: RuleEpochConfig,
) -> PolyphenolScaleProfile:
    """Fit order-independent centered scaling statistics strictly on active leaf samples."""
    active_sorted = sorted(
        (rec for rec in records if rec.active),
        key=lambda rec: rec.canonical_key,
    )
    v_floor = float(epoch_config.variance_floor)
    ox_vals = [rec.sample.ox_index for rec in active_sorted]
    moist_vals = [rec.sample.moisture_pct for rec in active_sorted]
    temp_vals = [rec.sample.drum_temp_c for rec in active_sorted]
    press_vals = [rec.sample.press_kpa for rec in active_sorted]

    return PolyphenolScaleProfile(
        rule_epoch=epoch_config.rule_epoch,
        active_count=len(active_sorted),
        variance_floor=v_floor,
        scale_clip=float(epoch_config.scale_clip),
        ox_stats=compute_channel_stats("ox_index", ox_vals, v_floor),
        moisture_stats=compute_channel_stats("moisture_pct", moist_vals, v_floor),
        temp_stats=compute_channel_stats("drum_temp_c", temp_vals, v_floor),
        press_stats=compute_channel_stats("press_kpa", press_vals, v_floor),
    )


def scale_leaf_records(
    records: Sequence[SanitizedLeafRecord],
    profile: PolyphenolScaleProfile,
) -> tuple[ScaledTeaSample, ...]:
    """Scale active tea samples using profile; masked samples emit strictly zero payload."""
    ordered = sorted(records, key=lambda rec: rec.canonical_key)
    clip = profile.scale_clip
    scaled_items: list[ScaledTeaSample] = []

    for rec in ordered:
        s = rec.sample
        if not rec.active:
            scaled_items.append(
                ScaledTeaSample(
                    canonical_key=rec.canonical_key,
                    harvest_lot=s.harvest_lot,
                    drum_id=s.drum_id,
                    ts_ms=s.ts_ms,
                    rule_epoch=profile.rule_epoch,
                    active=False,
                    mask_reason=rec.mask_reason,
                    raw_ox_index=0.0,
                    scaled_ox=0.0,
                    scaled_moisture=0.0,
                    scaled_temp=0.0,
                    scaled_press=0.0,
                    grad_ox=0.0,
                    grad_press=0.0,
                    ferm_energy=0.0,
                )
            )
            continue

        z_ox = _scale_value(s.ox_index, profile.ox_stats, clip)
        z_moist = _scale_value(s.moisture_pct, profile.moisture_stats, clip)
        z_temp = _scale_value(s.drum_temp_c, profile.temp_stats, clip)
        z_press = _scale_value(s.press_kpa, profile.press_stats, clip)
        # Fermentation stress index combines polyphenol oxidation rise, heat excess, and low moisture.
        ferm_energy = 0.55 * z_ox + 0.30 * z_temp - 0.15 * z_moist
        scaled_items.append(
            ScaledTeaSample(
                canonical_key=rec.canonical_key,
                harvest_lot=s.harvest_lot,
                drum_id=s.drum_id,
                ts_ms=s.ts_ms,
                rule_epoch=profile.rule_epoch,
                active=True,
                mask_reason=rec.mask_reason,
                raw_ox_index=s.ox_index,
                scaled_ox=z_ox,
                scaled_moisture=z_moist,
                scaled_temp=z_temp,
                scaled_press=z_press,
                grad_ox=s.grad_ox,
                grad_press=s.grad_press,
                ferm_energy=ferm_energy,
            )
        )
    return tuple(scaled_items)

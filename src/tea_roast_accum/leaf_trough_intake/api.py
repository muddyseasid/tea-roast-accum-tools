from __future__ import annotations

import math
from typing import Iterable, Sequence

from .types import (
    SENTINEL_VALUE,
    CanonicalKey,
    IntakeBatchResult,
    LeafDrumSample,
    MaskReason,
    SanitizedLeafRecord,
)


def _is_sentinel(value: float) -> bool:
    return math.isfinite(value) and abs(value - SENTINEL_VALUE) <= 1e-9


def _coerce_sample(item: LeafDrumSample | dict[str, object]) -> LeafDrumSample:
    if isinstance(item, LeafDrumSample):
        return item
    if isinstance(item, dict):
        return LeafDrumSample.from_dict(item)
    raise TypeError(f"Unsupported sample payload type: {type(item).__name__}")


def _tie_break_key(sample: LeafDrumSample) -> tuple[object, ...]:
    """Full-field deterministic sort key so duplicate tie-breaking is order-independent."""

    def safe_num(val: float) -> tuple[int, float]:
        if math.isnan(val):
            return (2, 0.0)
        if math.isinf(val):
            return (1, 1.0 if val > 0 else -1.0)
        return (0, val)

    return (
        sample.harvest_lot,
        sample.drum_id,
        int(sample.ts_ms),
        safe_num(sample.ox_index),
        safe_num(sample.moisture_pct),
        safe_num(sample.drum_temp_c),
        safe_num(sample.press_kpa),
        safe_num(sample.grad_ox),
        safe_num(sample.grad_press),
        1 if sample.purge_cycle else 0,
        1 if sample.empty_trough else 0,
    )


def classify_sample_mask(
    sample: LeafDrumSample,
    watermark_ms: int,
) -> tuple[bool, MaskReason]:
    """Evaluate causal watermark fence and sensor/maintenance mask rules."""
    if int(sample.ts_ms) > int(watermark_ms):
        return False, MaskReason.FUTURE_WATERMARK
    if sample.purge_cycle:
        return False, MaskReason.PURGE_CYCLE
    if sample.empty_trough:
        return False, MaskReason.EMPTY_TROUGH

    numeric_fields = (
        sample.ox_index,
        sample.moisture_pct,
        sample.drum_temp_c,
        sample.press_kpa,
        sample.grad_ox,
        sample.grad_press,
    )
    if any(not math.isfinite(val) for val in numeric_fields):
        return False, MaskReason.NON_FINITE
    if any(_is_sentinel(val) for val in numeric_fields):
        return False, MaskReason.SENTINEL_READING
    if sample.moisture_pct < 0.0 or sample.moisture_pct > 100.0:
        return False, MaskReason.OUT_OF_RANGE_MOISTURE
    return True, MaskReason.VALID


def canonical_sort_samples(samples: Iterable[LeafDrumSample]) -> list[LeafDrumSample]:
    """Sort tea samples strictly by canonical (harvest_lot, drum_id, ts_ms) order."""
    return sorted(samples, key=_tie_break_key)


def advance_watermark(current_watermark_ms: int, candidate_watermark_ms: int) -> int:
    """Advance causal event watermark monotonically without regressing."""
    return max(int(current_watermark_ms), int(candidate_watermark_ms))


def ingest_trough_batch(
    raw_samples: Iterable[LeafDrumSample | dict[str, object]],
    watermark_ms: int | None = None,
) -> IntakeBatchResult:
    """Ingest, deduplicate, mask, and canonically order a batch of leaf-drum samples."""
    parsed = [_coerce_sample(item) for item in raw_samples]
    if watermark_ms is None:
        resolved_wm = max((int(s.ts_ms) for s in parsed), default=0)
    else:
        resolved_wm = int(watermark_ms)

    ordered = canonical_sort_samples(parsed)
    unique_samples: list[LeafDrumSample] = []
    seen_keys: set[CanonicalKey] = set()
    duplicates = 0
    for sample in ordered:
        key = sample.canonical_key()
        if key in seen_keys:
            duplicates += 1
            continue
        seen_keys.add(key)
        unique_samples.append(sample)

    active_records: list[SanitizedLeafRecord] = []
    masked_records: list[SanitizedLeafRecord] = []
    future_records: list[SanitizedLeafRecord] = []
    drum_counts: dict[str, int] = {}

    for sample in unique_samples:
        is_active, reason = classify_sample_mask(sample, resolved_wm)
        record = SanitizedLeafRecord(
            sample=sample,
            active=is_active,
            mask_reason=reason,
            canonical_key=sample.canonical_key(),
        )
        if reason is MaskReason.FUTURE_WATERMARK:
            future_records.append(record)
        elif is_active:
            active_records.append(record)
            drum_counts[sample.drum_id] = drum_counts.get(sample.drum_id, 0) + 1
        else:
            masked_records.append(record)

    sorted_drum_counts = {drum: drum_counts[drum] for drum in sorted(drum_counts)}
    return IntakeBatchResult(
        watermark_ms=resolved_wm,
        active_records=tuple(active_records),
        masked_records=tuple(masked_records),
        future_quarantined=tuple(future_records),
        drum_counts=sorted_drum_counts,
        duplicate_keys_dropped=duplicates,
    )


def partition_by_drum(
    records: Sequence[SanitizedLeafRecord],
) -> dict[str, tuple[SanitizedLeafRecord, ...]]:
    """Partition sanitized records by drum_id in deterministic sorted drum order."""
    grouped: dict[str, list[SanitizedLeafRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.sample.drum_id, []).append(rec)
    return {
        drum: tuple(sorted(items, key=lambda r: r.canonical_key))
        for drum, items in sorted(grouped.items())
    }


def slice_micro_batches(
    samples: Sequence[LeafDrumSample],
    micro_batch_size: int,
) -> list[list[LeafDrumSample]]:
    """Split a sample sequence into deterministic micro-batches."""
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    return [
        list(samples[idx : idx + micro_batch_size])
        for idx in range(0, len(samples), micro_batch_size)
    ]

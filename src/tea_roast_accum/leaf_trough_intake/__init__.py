"""Leaf trough and fixation drum telemetry intake with causal watermark and masking."""

from .api import (
    advance_watermark,
    canonical_sort_samples,
    classify_sample_mask,
    ingest_trough_batch,
    partition_by_drum,
    slice_micro_batches,
)
from .types import (
    SENTINEL_VALUE,
    CanonicalKey,
    IntakeBatchResult,
    LeafDrumSample,
    MaskReason,
    SanitizedLeafRecord,
)

__all__ = [
    "SENTINEL_VALUE",
    "CanonicalKey",
    "IntakeBatchResult",
    "LeafDrumSample",
    "MaskReason",
    "SanitizedLeafRecord",
    "advance_watermark",
    "canonical_sort_samples",
    "classify_sample_mask",
    "ingest_trough_batch",
    "partition_by_drum",
    "slice_micro_batches",
]

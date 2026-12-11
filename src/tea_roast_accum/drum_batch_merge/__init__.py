"""Canonical multi-drum micro-unit integer reduction and late-batch retraction."""

from .api import (
    build_batch_delta,
    combine_drum_buckets,
    compute_numeric_digest,
    empty_merged_state,
    float_to_micro,
    merge_drum_states,
    reduce_gradient_only_state,
    reduce_scaled_samples,
    retract_batch_delta,
    subtract_drum_buckets,
)
from .types import (
    HASH_MODULUS,
    MICRO_SCALE,
    MICRO_SCALE_SQ,
    BatchMergeDelta,
    DrumMicroBucket,
    MergedDrumState,
)

__all__ = [
    "HASH_MODULUS",
    "MICRO_SCALE",
    "MICRO_SCALE_SQ",
    "BatchMergeDelta",
    "DrumMicroBucket",
    "MergedDrumState",
    "build_batch_delta",
    "combine_drum_buckets",
    "compute_numeric_digest",
    "empty_merged_state",
    "float_to_micro",
    "merge_drum_states",
    "reduce_gradient_only_state",
    "reduce_scaled_samples",
    "retract_batch_delta",
    "subtract_drum_buckets",
]

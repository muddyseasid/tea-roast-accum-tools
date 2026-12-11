from __future__ import annotations

import hashlib
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Iterable, Sequence

from tea_roast_accum.leaf_trough_intake.types import CanonicalKey
from tea_roast_accum.polyphenol_scaler.types import ScaledTeaSample
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import (
    HASH_MODULUS,
    MICRO_SCALE,
    BatchMergeDelta,
    DrumMicroBucket,
    MergedDrumState,
)

_DECIMAL_SCALE = Decimal(MICRO_SCALE)


def float_to_micro(value: float) -> int:
    """Convert finite float to exact integer micro-units (10**8) without offset loss."""
    scaled = Decimal(repr(float(value))) * _DECIMAL_SCALE
    return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def _canonical_key_hash_int(key: CanonicalKey) -> int:
    payload = f"{key[0]}|{key[1]}|{key[2]}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def _bound_key(a: CanonicalKey | None, b: CanonicalKey | None, pick_min: bool) -> CanonicalKey | None:
    if a is None:
        return b
    if b is None:
        return a
    return (a if a <= b else b) if pick_min else (a if a >= b else b)


def compute_numeric_digest(rule_epoch: int, drum_buckets: dict[str, DrumMicroBucket]) -> str:
    """Compute canonical order-independent digest over active micro-unit totals."""
    hasher = hashlib.sha256()
    hasher.update(f"epoch={rule_epoch}".encode("utf-8"))
    for drum_id in sorted(drum_buckets):
        b = drum_buckets[drum_id]
        if b.active_count <= 0:
            continue
        row = (
            f"|{drum_id}:{b.active_count}:{b.ox_sum_micro}:{b.scaled_ox_sum_micro}:"
            f"{b.scaled_moist_sum_micro}:{b.scaled_temp_sum_micro}:{b.scaled_press_sum_micro}:"
            f"{b.grad_ox_sum_micro}:{b.grad_press_sum_micro}:{b.ferm_energy_sum_micro}:"
            f"{b.ferm_energy_sq_sum_micro2}:{b.key_ring_sum}"
        )
        hasher.update(row.encode("utf-8"))
    return hasher.hexdigest()


def empty_merged_state(rule_epoch: int, packing_policy: str = "canonical") -> MergedDrumState:
    return MergedDrumState(
        rule_epoch=int(rule_epoch), packing_policy=packing_policy,
        drum_buckets={}, retracted_keys=frozenset(),
        numeric_digest=compute_numeric_digest(int(rule_epoch), {}),
    )


def combine_drum_buckets(left: DrumMicroBucket, right: DrumMicroBucket) -> DrumMicroBucket:
    """Associative, commutative exact integer merge of two buckets for the same drum."""
    if left.drum_id != right.drum_id:
        raise ValueError(f"Cannot combine different drums: {left.drum_id} vs {right.drum_id}")
    return DrumMicroBucket(
        drum_id=left.drum_id,
        active_count=left.active_count + right.active_count,
        masked_count=left.masked_count + right.masked_count,
        ox_sum_micro=left.ox_sum_micro + right.ox_sum_micro,
        scaled_ox_sum_micro=left.scaled_ox_sum_micro + right.scaled_ox_sum_micro,
        scaled_moist_sum_micro=left.scaled_moist_sum_micro + right.scaled_moist_sum_micro,
        scaled_temp_sum_micro=left.scaled_temp_sum_micro + right.scaled_temp_sum_micro,
        scaled_press_sum_micro=left.scaled_press_sum_micro + right.scaled_press_sum_micro,
        grad_ox_sum_micro=left.grad_ox_sum_micro + right.grad_ox_sum_micro,
        grad_press_sum_micro=left.grad_press_sum_micro + right.grad_press_sum_micro,
        ferm_energy_sum_micro=left.ferm_energy_sum_micro + right.ferm_energy_sum_micro,
        ferm_energy_sq_sum_micro2=left.ferm_energy_sq_sum_micro2 + right.ferm_energy_sq_sum_micro2,
        key_ring_sum=(left.key_ring_sum + right.key_ring_sum) % HASH_MODULUS,
        first_key=_bound_key(left.first_key, right.first_key, True),
        last_key=_bound_key(left.last_key, right.last_key, False),
    )


def subtract_drum_buckets(base: DrumMicroBucket, delta: DrumMicroBucket) -> DrumMicroBucket:
    """Exact inverse subtraction for late-shard retraction."""
    if base.drum_id != delta.drum_id:
        raise ValueError(f"Cannot retract drum {delta.drum_id} from {base.drum_id}")
    new_active = max(0, base.active_count - delta.active_count)
    new_masked = max(0, base.masked_count - delta.masked_count)
    if new_active == 0:
        return DrumMicroBucket(drum_id=base.drum_id, active_count=0, masked_count=new_masked)
    return DrumMicroBucket(
        drum_id=base.drum_id, active_count=new_active, masked_count=new_masked,
        ox_sum_micro=base.ox_sum_micro - delta.ox_sum_micro,
        scaled_ox_sum_micro=base.scaled_ox_sum_micro - delta.scaled_ox_sum_micro,
        scaled_moist_sum_micro=base.scaled_moist_sum_micro - delta.scaled_moist_sum_micro,
        scaled_temp_sum_micro=base.scaled_temp_sum_micro - delta.scaled_temp_sum_micro,
        scaled_press_sum_micro=base.scaled_press_sum_micro - delta.scaled_press_sum_micro,
        grad_ox_sum_micro=base.grad_ox_sum_micro - delta.grad_ox_sum_micro,
        grad_press_sum_micro=base.grad_press_sum_micro - delta.grad_press_sum_micro,
        ferm_energy_sum_micro=base.ferm_energy_sum_micro - delta.ferm_energy_sum_micro,
        ferm_energy_sq_sum_micro2=max(0, base.ferm_energy_sq_sum_micro2 - delta.ferm_energy_sq_sum_micro2),
        key_ring_sum=(base.key_ring_sum - delta.key_ring_sum) % HASH_MODULUS,
        first_key=base.first_key, last_key=base.last_key,
    )


def reduce_scaled_samples(
    samples: Sequence[ScaledTeaSample],
    epoch_config: RuleEpochConfig,
    packing_policy: str = "canonical",
) -> MergedDrumState:
    """Reduce scaled tea samples in canonical (harvest_lot, drum_id, ts_ms) order."""
    buckets: dict[str, DrumMicroBucket] = {}
    for item in sorted(samples, key=lambda s: s.canonical_key):
        prev = buckets.get(item.drum_id, DrumMicroBucket(drum_id=item.drum_id))
        if not item.active:
            step = DrumMicroBucket(drum_id=item.drum_id, masked_count=1)
        else:
            fe_micro = float_to_micro(item.ferm_energy)
            step = DrumMicroBucket(
                drum_id=item.drum_id, active_count=1,
                ox_sum_micro=float_to_micro(item.raw_ox_index),
                scaled_ox_sum_micro=float_to_micro(item.scaled_ox),
                scaled_moist_sum_micro=float_to_micro(item.scaled_moisture),
                scaled_temp_sum_micro=float_to_micro(item.scaled_temp),
                scaled_press_sum_micro=float_to_micro(item.scaled_press),
                grad_ox_sum_micro=float_to_micro(item.grad_ox),
                grad_press_sum_micro=float_to_micro(item.grad_press),
                ferm_energy_sum_micro=fe_micro, ferm_energy_sq_sum_micro2=fe_micro * fe_micro,
                key_ring_sum=_canonical_key_hash_int(item.canonical_key) % HASH_MODULUS,
                first_key=item.canonical_key, last_key=item.canonical_key,
            )
        buckets[item.drum_id] = combine_drum_buckets(prev, step)

    ordered = {k: buckets[k] for k in sorted(buckets)}
    return MergedDrumState(
        rule_epoch=epoch_config.rule_epoch, packing_policy=packing_policy,
        drum_buckets=ordered, retracted_keys=frozenset(),
        numeric_digest=compute_numeric_digest(epoch_config.rule_epoch, ordered),
    )


def merge_drum_states(states: Iterable[MergedDrumState]) -> MergedDrumState:
    """Associatively merge multiple shard or micro-batch MergedDrumState objects."""
    state_list = list(states)
    if not state_list:
        return empty_merged_state(rule_epoch=1)
    target_epoch = state_list[0].rule_epoch
    policy = state_list[0].packing_policy
    combined: dict[str, DrumMicroBucket] = {}
    retracted: set[str] = set()
    for st in state_list:
        if st.rule_epoch != target_epoch:
            raise ValueError(f"Cannot merge states across rule epochs: {target_epoch} vs {st.rule_epoch}")
        retracted.update(st.retracted_keys)
        for drum_id, bucket in st.drum_buckets.items():
            combined[drum_id] = combine_drum_buckets(combined[drum_id], bucket) if drum_id in combined else bucket
    ordered = {k: combined[k] for k in sorted(combined)}
    return MergedDrumState(
        rule_epoch=target_epoch, packing_policy=policy, drum_buckets=ordered,
        retracted_keys=frozenset(retracted), numeric_digest=compute_numeric_digest(target_epoch, ordered),
    )


def build_batch_delta(
    batch_key: str, samples: Sequence[ScaledTeaSample],
    epoch_config: RuleEpochConfig, packing_policy: str = "canonical",
) -> BatchMergeDelta:
    """Create a reversible BatchMergeDelta for a committed batch."""
    return BatchMergeDelta(
        batch_key=batch_key, rule_epoch=epoch_config.rule_epoch,
        state=reduce_scaled_samples(samples, epoch_config, packing_policy=packing_policy),
    )


def reduce_gradient_only_state(
    samples: Sequence[ScaledTeaSample],
    epoch_config: RuleEpochConfig,
    packing_policy: str = "canonical",
) -> MergedDrumState:
    """Reduce only rolling-gradient micro totals needed by the press bank.

    The rolling accumulator consumes ``active_count`` and the exact integer
    ``grad_ox/grad_press`` sums per drum; scaled feature channels and ferm
    energy are irrelevant to it, so skipping their micro conversion keeps the
    release-gated rolling path linear and light.
    """
    buckets: dict[str, DrumMicroBucket] = {}
    for item in sorted(samples, key=lambda s: s.canonical_key):
        prev = buckets.get(item.drum_id, DrumMicroBucket(drum_id=item.drum_id))
        if not item.active:
            step = DrumMicroBucket(drum_id=item.drum_id, masked_count=1)
        else:
            step = DrumMicroBucket(
                drum_id=item.drum_id,
                active_count=1,
                grad_ox_sum_micro=float_to_micro(item.grad_ox),
                grad_press_sum_micro=float_to_micro(item.grad_press),
            )
        buckets[item.drum_id] = combine_drum_buckets(prev, step)
    ordered = {k: buckets[k] for k in sorted(buckets)}
    return MergedDrumState(
        rule_epoch=epoch_config.rule_epoch, packing_policy=packing_policy,
        drum_buckets=ordered, retracted_keys=frozenset(),
        numeric_digest=compute_numeric_digest(epoch_config.rule_epoch, ordered),
    )


def retract_batch_delta(base_state: MergedDrumState, delta: BatchMergeDelta) -> MergedDrumState:
    """Idempotently retract a late or invalid batch delta from base_state."""
    if delta.batch_key in base_state.retracted_keys:
        return base_state
    if base_state.rule_epoch != delta.rule_epoch:
        raise ValueError(f"Epoch mismatch during retraction: {base_state.rule_epoch} vs {delta.rule_epoch}")
    updated: dict[str, DrumMicroBucket] = dict(base_state.drum_buckets)
    for drum_id, d_bucket in delta.state.drum_buckets.items():
        if drum_id not in updated:
            continue
        remaining = subtract_drum_buckets(updated[drum_id], d_bucket)
        if remaining.active_count == 0 and remaining.masked_count == 0:
            del updated[drum_id]
        else:
            updated[drum_id] = remaining
    ordered = {k: updated[k] for k in sorted(updated)}
    return MergedDrumState(
        rule_epoch=base_state.rule_epoch, packing_policy=base_state.packing_policy,
        drum_buckets=ordered, retracted_keys=base_state.retracted_keys | {delta.batch_key},
        numeric_digest=compute_numeric_digest(base_state.rule_epoch, ordered),
    )

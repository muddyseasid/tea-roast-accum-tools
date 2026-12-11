from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from tea_roast_accum.drum_batch_merge.api import (
    build_batch_delta,
    merge_drum_states,
    reduce_scaled_samples,
    retract_batch_delta,
)
from tea_roast_accum.drum_batch_merge.types import MergedDrumState
from tea_roast_accum.leaf_trough_intake.api import ingest_trough_batch
from tea_roast_accum.leaf_trough_intake.types import SENTINEL_VALUE, LeafDrumSample
from tea_roast_accum.overferm_drift_gate.api import evaluate_overferm_gate
from tea_roast_accum.polyphenol_scaler.api import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roll_press_accum.api import accumulate_micro_states
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import BenchmarkReport, FiveRegimeParityReport, RegimeSnapshot

BASE_TS_MS: int = 1_710_000_000_000


def generate_synthetic_tea_samples(
    count: int = 48, seed: int = 9914, high_offset: float = 1e8,
    include_masked: bool = True, include_future: bool = True, include_outlier_drum: bool = True,
) -> tuple[list[LeafDrumSample], int]:
    """Generate realistic multi-drum tea fixation and rolling telemetry samples."""
    rng = random.Random(seed)
    drums = ("DRUM-01", "DRUM-02", "DRUM-03", "DRUM-04")
    lots = ("LOT-2026-A", "LOT-2026-B", "LOT-2026-C")
    samples: list[LeafDrumSample] = []
    watermark_ms = BASE_TS_MS + max(1, count) * 1000

    for idx in range(count):
        drum = drums[idx % len(drums)]
        is_outlier = include_outlier_drum and drum == "DRUM-04"
        samples.append(
            LeafDrumSample(
                harvest_lot=lots[idx % len(lots)], drum_id=drum, ts_ms=BASE_TS_MS + idx * 1000,
                ox_index=high_offset + (rng.uniform(4.8, 6.4) if is_outlier else rng.uniform(-0.45, 0.45)),
                moisture_pct=rng.uniform(38.0, 44.0) if is_outlier else rng.uniform(56.0, 64.0),
                drum_temp_c=rng.uniform(252.0, 266.0) if is_outlier else rng.uniform(210.0, 224.0),
                press_kpa=rng.uniform(62.0, 74.0) if is_outlier else rng.uniform(36.0, 48.0),
                grad_ox=rng.uniform(1.2, 2.1) if is_outlier else rng.uniform(-0.25, 0.35),
                grad_press=rng.uniform(0.9, 1.5) if is_outlier else rng.uniform(-0.2, 0.25),
            )
        )

    if include_masked:
        samples.extend([
            LeafDrumSample("LOT-2026-A", "DRUM-01", BASE_TS_MS + 50, high_offset + 999.0, 55.0, 290.0, 80.0, 50.0, -40.0, purge_cycle=True),
            LeafDrumSample("LOT-2026-B", "DRUM-02", BASE_TS_MS + 150, SENTINEL_VALUE, 60.0, 215.0, 40.0, 10.0, 10.0),
            LeafDrumSample("LOT-2026-C", "DRUM-03", BASE_TS_MS + 250, high_offset + 123.0, 58.0, 220.0, 41.0, -22.0, 18.0, empty_trough=True),
        ])
    if include_future:
        samples.append(
            LeafDrumSample("LOT-2026-A", "DRUM-01", watermark_ms + 60_000, high_offset + 500.0, 30.0, 280.0, 90.0, 9.0, 9.0)
        )
    return samples, watermark_ms


def _snapshot_from_states(
    regime: str, partial_states: Sequence[MergedDrumState], epoch_config: RuleEpochConfig
) -> RegimeSnapshot:
    merged = merge_drum_states(partial_states)
    grad_step = accumulate_micro_states(partial_states, epoch_config, macro_step=1)
    verdict = evaluate_overferm_gate(merged, grad_step, epoch_config)
    g_ox, g_pr = merged.global_grad_vector()
    return RegimeSnapshot(
        regime=regime, active_count=merged.total_active, global_ox_mean=merged.global_ox_mean(),
        global_ferm_energy_mean=merged.global_ferm_energy_mean(), grad_ox=g_ox, grad_press=g_pr,
        decayed_grad_ox=grad_step.decayed_grad_ox, decayed_grad_press=grad_step.decayed_grad_press,
        weighted_drift_score=verdict.weighted_drift_score, numeric_digest=merged.numeric_digest,
        status=verdict.status.value,
    )


def _max_regime_diff(ref: RegimeSnapshot, other: RegimeSnapshot) -> float:
    return max(
        abs(ref.global_ox_mean - other.global_ox_mean),
        abs(ref.global_ferm_energy_mean - other.global_ferm_energy_mean),
        abs(ref.grad_ox - other.grad_ox),
        abs(ref.grad_press - other.grad_press),
        abs(ref.decayed_grad_ox - other.decayed_grad_ox),
        abs(ref.decayed_grad_press - other.decayed_grad_press),
        abs(ref.weighted_drift_score - other.weighted_drift_score),
    )


def verify_five_regime_parity(
    samples: Sequence[LeafDrumSample], epoch_config: RuleEpochConfig, watermark_ms: int,
    micro_batch_size: int = 5, seed: int = 9914, tolerance: float = 1e-12,
) -> FiveRegimeParityReport:
    """Verify exact equivalence across single, micro, full, shuffled, and sharded runs."""
    intake = ingest_trough_batch(samples, watermark_ms=watermark_ms)
    all_records = intake.active_records + intake.masked_records
    scaled = scale_leaf_records(all_records, fit_polyphenol_profile(all_records, epoch_config))

    full_state = reduce_scaled_samples(scaled, epoch_config)
    full_snap = _snapshot_from_states("full_batch", [full_state], epoch_config)
    single_snap = _snapshot_from_states("single_record", [reduce_scaled_samples([x], epoch_config) for x in scaled], epoch_config)

    step_sz = max(1, int(micro_batch_size))
    micro_states = [reduce_scaled_samples(scaled[i : i + step_sz], epoch_config) for i in range(0, len(scaled), step_sz)]
    micro_snap = _snapshot_from_states("micro_batch", micro_states, epoch_config)

    shuffled_raw = list(samples)
    random.Random(seed).shuffle(shuffled_raw)
    shuf_in = ingest_trough_batch(shuffled_raw, watermark_ms=watermark_ms)
    shuf_recs = shuf_in.active_records + shuf_in.masked_records
    shuf_scaled = scale_leaf_records(shuf_recs, fit_polyphenol_profile(shuf_recs, epoch_config))
    shuf_snap = _snapshot_from_states("shuffled", [reduce_scaled_samples(shuf_scaled, epoch_config)], epoch_config)

    by_drum: dict[str, list] = {}
    for item in scaled:
        by_drum.setdefault(item.drum_id, []).append(item)
    shard_states = [reduce_scaled_samples(by_drum[d], epoch_config) for d in sorted(by_drum)]
    shard_snap = _snapshot_from_states("sharded_by_drum", shard_states, epoch_config)

    regimes = {
        "full_batch": full_snap, "single_record": single_snap, "micro_batch": micro_snap,
        "shuffled": shuf_snap, "sharded_by_drum": shard_snap,
    }
    max_delta = max(_max_regime_diff(full_snap, snap) for snap in regimes.values())
    digests_equal = len({snap.numeric_digest for snap in regimes.values()}) == 1

    active_only = [item for item in scaled if item.active]
    clean_snap = _snapshot_from_states("active_only", [reduce_scaled_samples(active_only, epoch_config)], epoch_config)
    masked_ok = _max_regime_diff(full_snap, clean_snap) <= tolerance and clean_snap.numeric_digest == full_snap.numeric_digest

    if active_only:
        delta = build_batch_delta("late-probe-batch", active_only[: max(1, len(active_only) // 4)], epoch_config)
        merged_plus = merge_drum_states([full_state, delta.state])
        retracted_once = retract_batch_delta(merged_plus, delta)
        retracted_twice = retract_batch_delta(retracted_once, delta)
        retraction_ok = (
            retracted_once.numeric_digest == full_state.numeric_digest
            and retracted_twice.numeric_digest == full_state.numeric_digest
        )
    else:
        retraction_ok = True

    return FiveRegimeParityReport(
        passed=(max_delta <= tolerance and digests_equal and masked_ok and retraction_ok),
        tolerance=tolerance, max_abs_delta=max_delta, digest_all_equal=digests_equal,
        masked_zero_contribution_ok=masked_ok, retraction_exact_ok=retraction_ok, regimes=regimes,
    )


def run_streaming_benchmark(
    epoch_config: RuleEpochConfig, items_total: int = 400, batches: int = 10, seed: int = 9914
) -> BenchmarkReport:
    """Measure throughput, P95 batch latency, and tracemalloc peak memory."""
    safe_batches = max(1, int(batches))
    per_batch = max(1, max(safe_batches, int(items_total)) // safe_batches)
    actual_total = per_batch * safe_batches
    latencies: list[float] = []
    running_state: MergedDrumState | None = None

    tracemalloc.start()
    t_start = time.perf_counter()
    try:
        for b_idx in range(safe_batches):
            t0 = time.perf_counter()
            raw, wm = generate_synthetic_tea_samples(
                count=per_batch, seed=seed + b_idx, include_masked=True,
                include_future=False, include_outlier_drum=(b_idx % 3 == 0),
            )
            intake = ingest_trough_batch(raw, watermark_ms=wm)
            recs = intake.active_records + intake.masked_records
            scaled = scale_leaf_records(recs, fit_polyphenol_profile(recs, epoch_config))
            b_state = reduce_scaled_samples(scaled, epoch_config)
            running_state = b_state if running_state is None else merge_drum_states([running_state, b_state])
            grad = accumulate_micro_states([b_state], epoch_config, macro_step=b_idx)
            evaluate_overferm_gate(running_state, grad, epoch_config)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    elapsed_ms = max(1e-3, (time.perf_counter() - t_start) * 1000.0)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
    return BenchmarkReport(
        items_total=actual_total, batches=safe_batches, elapsed_ms=elapsed_ms,
        items_per_sec=actual_total / (elapsed_ms / 1000.0), p95_batch_ms=sorted_lat[p95_idx],
        peak_memory_bytes=int(peak_bytes), bytes_per_item=peak_bytes / float(actual_total),
    )

from __future__ import annotations

import hashlib
import math
from typing import Mapping

from tea_roast_accum.drum_batch_merge.types import DrumMicroBucket, MergedDrumState
from tea_roast_accum.roll_press_accum.types import RollPressGradStep
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import DriftVerdictStatus, DrumDriftAssessment, OverfermBatchVerdict


def stabilized_drum_weights(
    score_map: Mapping[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute overflow/underflow-safe normalized drum weights via max-shifted exponents."""
    if not score_map:
        return {}

    safe_temp = max(1e-9, float(temperature))
    ordered_keys = sorted(score_map.keys())
    scaled: dict[str, float] = {}
    for key in ordered_keys:
        val = float(score_map[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite drift weight score for drum {key}: {val}")
        scaled[key] = val / safe_temp

    max_logit = max(scaled.values())
    exps: dict[str, float] = {}
    for key in ordered_keys:
        shifted = scaled[key] - max_logit
        exps[key] = 0.0 if shifted < -700.0 else math.exp(shifted)

    denom = math.fsum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(ordered_keys))
        return {key: uniform for key in ordered_keys}

    return {key: exps[key] / denom for key in ordered_keys}


def compute_drum_drift_score(bucket: DrumMicroBucket) -> tuple[float, float, float]:
    """Derive deterministic reddening/yellowing drift score for a single fixation drum."""
    if bucket.active_count <= 0:
        return (0.0, 0.0, 0.0)
    fe_mean = bucket.ferm_energy_mean()
    fe_std = math.sqrt(max(0.0, bucket.ferm_energy_var()))
    mean_g_ox = bucket.grad_ox_total() / float(bucket.active_count)
    mean_g_pr = bucket.grad_press_total() / float(bucket.active_count)
    grad_mag = math.hypot(mean_g_ox, mean_g_pr)
    # Positive oxidation/heat surge plus instability and rolling gradient pressure.
    drift_score = max(0.0, fe_mean) + 0.45 * fe_std + 0.35 * grad_mag
    return (drift_score, fe_std, grad_mag)


def _reconcile_digest(
    rule_epoch: int,
    status: DriftVerdictStatus,
    quarantined: tuple[str, ...],
    weighted_drift: float,
    previous_digest: str,
) -> str:
    payload = (
        f"ep={rule_epoch}|st={status.value}|q={','.join(quarantined)}|"
        f"wd={weighted_drift:.12f}|prev={previous_digest}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluate_overferm_gate(
    merged_state: MergedDrumState,
    grad_step: RollPressGradStep,
    epoch_config: RuleEpochConfig,
    previous_chain_digest: str = "genesis",
) -> OverfermBatchVerdict:
    """Evaluate per-drum over-fermentation drift, isolate outlier drums, and score batch."""
    if merged_state.rule_epoch != epoch_config.rule_epoch:
        raise ValueError(
            f"Rule epoch mismatch in drift gate: state {merged_state.rule_epoch} != {epoch_config.rule_epoch}"
        )

    threshold = float(epoch_config.drift_threshold)
    active_buckets = {
        drum_id: bucket
        for drum_id, bucket in sorted(merged_state.drum_buckets.items())
        if bucket.active_count > 0
    }
    if not active_buckets:
        digest = _reconcile_digest(
            epoch_config.rule_epoch,
            DriftVerdictStatus.EMPTY,
            (),
            0.0,
            previous_chain_digest,
        )
        return OverfermBatchVerdict(
            rule_epoch=epoch_config.rule_epoch,
            status=DriftVerdictStatus.EMPTY,
            drift_threshold=threshold,
            weighted_drift_score=0.0,
            weighted_ox_mean=0.0,
            grad_clipped_norm=grad_step.clipped_norm,
            healthy_drums=(),
            quarantined_drums=(),
            assessments=(),
            reconcile_chain_digest=digest,
        )

    raw_metrics: dict[str, tuple[float, float, float]] = {}
    healthy_scores: dict[str, float] = {}
    quarantined_list: list[str] = []
    healthy_list: list[str] = []

    for drum_id, bucket in active_buckets.items():
        drift_score, fe_std, grad_mag = compute_drum_drift_score(bucket)
        raw_metrics[drum_id] = (drift_score, fe_std, grad_mag)
        if drift_score > threshold:
            quarantined_list.append(drum_id)
        else:
            healthy_list.append(drum_id)
            healthy_scores[drum_id] = -drift_score

    weights = stabilized_drum_weights(healthy_scores, temperature=epoch_config.weight_temp)
    assessments: list[DrumDriftAssessment] = []
    for drum_id, bucket in active_buckets.items():
        drift_score, fe_std, grad_mag = raw_metrics[drum_id]
        is_quarantined = drum_id in quarantined_list
        reason = "overferm_drift_exceeded" if is_quarantined else "within_tolerance"
        assessments.append(
            DrumDriftAssessment(
                drum_id=drum_id,
                active_count=bucket.active_count,
                ferm_energy_mean=bucket.ferm_energy_mean(),
                ferm_energy_std=fe_std,
                mean_grad_mag=grad_mag,
                drift_score=drift_score,
                weight=0.0 if is_quarantined else weights[drum_id],
                quarantined=is_quarantined,
                reason=reason,
            )
        )

    if healthy_list:
        weighted_drift = math.fsum(
            weights[d] * raw_metrics[d][0] for d in healthy_list
        )
        weighted_ox = math.fsum(
            weights[d] * active_buckets[d].ox_mean() for d in healthy_list
        )
    else:
        weighted_drift = math.fsum(
            raw_metrics[d][0] for d in quarantined_list
        ) / float(len(quarantined_list))
        weighted_ox = merged_state.global_ox_mean()

    if not healthy_list:
        status = DriftVerdictStatus.OVERFERM_HALT
    elif quarantined_list:
        status = DriftVerdictStatus.PARTIAL_QUARANTINE
    elif weighted_drift >= 0.75 * threshold:
        status = DriftVerdictStatus.WATCH
    else:
        status = DriftVerdictStatus.NOMINAL

    q_tuple = tuple(sorted(quarantined_list))
    h_tuple = tuple(sorted(healthy_list))
    digest = _reconcile_digest(
        epoch_config.rule_epoch,
        status,
        q_tuple,
        weighted_drift,
        previous_chain_digest,
    )
    return OverfermBatchVerdict(
        rule_epoch=epoch_config.rule_epoch,
        status=status,
        drift_threshold=threshold,
        weighted_drift_score=weighted_drift,
        weighted_ox_mean=weighted_ox,
        grad_clipped_norm=grad_step.clipped_norm,
        healthy_drums=h_tuple,
        quarantined_drums=q_tuple,
        assessments=tuple(assessments),
        reconcile_chain_digest=digest,
    )

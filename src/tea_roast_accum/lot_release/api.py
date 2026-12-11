"""Lot-local fermentation equivalence and drum packing arrangement.

The module is the lot-centric batch interface core: every harvest lot is scored
through the exact same canonical pipeline as a standalone whole-lot run, and
the packing planner arranges released lots across drums with an explicit
mixed-vs-separate tradeoff rationale.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from tea_roast_accum.drum_batch_merge.api import merge_drum_states, reduce_scaled_samples
from tea_roast_accum.drum_batch_merge.types import DrumMicroBucket
from tea_roast_accum.leaf_trough_intake.api import ingest_trough_batch
from tea_roast_accum.leaf_trough_intake.types import LeafDrumSample
from tea_roast_accum.overferm_drift_gate.api import compute_drum_drift_score, evaluate_overferm_gate
from tea_roast_accum.polyphenol_scaler.api import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roll_press_accum.api import accumulate_micro_states
from tea_roast_accum.tea_epoch_ledger.types import RuleEpochConfig

from .types import DrumAssignment, LotReleaseAssessment, PackingPlan

DEFAULT_DRUM_POOL: tuple[str, ...] = ("DRUM-01", "DRUM-02", "DRUM-03", "DRUM-04")
WATCH_BAND_RATIO = 0.75

_POLICY_ALIASES: dict[str, str] = {
    "": "auto",
    "canonical": "auto",
    "auto": "auto",
    "lot_auto": "auto",
    "lot_aware": "auto",
    "system": "auto",
    "balanced": "auto",
    "mixed": "mixed",
    "mix": "mixed",
    "lot_mixed": "mixed",
    "co_roast": "mixed",
    "together": "mixed",
    "separate": "separate",
    "split": "separate",
    "lot_separate": "separate",
    "solo": "separate",
    "alone": "separate",
    "one_per_drum": "separate",
}


def normalize_packing_policy(packing_policy: str | None = None, packing_mode: str | None = None) -> str:
    """Normalize the many accepted packing-policy spellings to auto/mixed/separate."""
    raw = str(packing_mode or packing_policy or "auto").strip().lower()
    return _POLICY_ALIASES.get(raw, "auto")


def resolve_drum_pool(
    available_drums: Sequence[str] | int | str | None = None,
    drum_count: int | None = None,
    observed_drums: Sequence[str] = (),
) -> list[str] | None:
    """Resolve the usable drum pool from an explicit list/count or observations."""
    if isinstance(available_drums, str):
        text = available_drums.strip()
        if text.isdigit():
            available_drums = int(text)
        elif text:
            return [item.strip() for item in text.split(",") if item.strip()]
    if isinstance(available_drums, int) and not isinstance(available_drums, bool):
        return [f"DRUM-{idx:02d}" for idx in range(1, max(0, int(available_drums)) + 1)]
    if isinstance(available_drums, Sequence) and not isinstance(available_drums, (str, bytes)):
        return [str(d) for d in available_drums]
    if drum_count is not None:
        return [f"DRUM-{idx:02d}" for idx in range(1, max(0, int(drum_count)) + 1)]
    observed = sorted({str(d) for d in observed_drums if str(d)})
    return observed or list(DEFAULT_DRUM_POOL)


def pool_drum_buckets(pool_id: str, buckets: Sequence[DrumMicroBucket]) -> DrumMicroBucket:
    """Sum same-lot per-drum buckets into one lot-level exact micro bucket."""
    if not buckets:
        return DrumMicroBucket(drum_id=pool_id)
    active = sum(b.active_count for b in buckets)
    masked = sum(b.masked_count for b in buckets)
    if active <= 0:
        return DrumMicroBucket(drum_id=pool_id, active_count=0, masked_count=masked)
    first_keys = [b.first_key for b in buckets if b.first_key is not None]
    last_keys = [b.last_key for b in buckets if b.last_key is not None]
    return DrumMicroBucket(
        drum_id=pool_id,
        active_count=active,
        masked_count=masked,
        ox_sum_micro=sum(b.ox_sum_micro for b in buckets),
        scaled_ox_sum_micro=sum(b.scaled_ox_sum_micro for b in buckets),
        scaled_moist_sum_micro=sum(b.scaled_moist_sum_micro for b in buckets),
        scaled_temp_sum_micro=sum(b.scaled_temp_sum_micro for b in buckets),
        scaled_press_sum_micro=sum(b.scaled_press_sum_micro for b in buckets),
        grad_ox_sum_micro=sum(b.grad_ox_sum_micro for b in buckets),
        grad_press_sum_micro=sum(b.grad_press_sum_micro for b in buckets),
        ferm_energy_sum_micro=sum(b.ferm_energy_sum_micro for b in buckets),
        ferm_energy_sq_sum_micro2=sum(b.ferm_energy_sq_sum_micro2 for b in buckets),
        key_ring_sum=sum(b.key_ring_sum for b in buckets) % (1 << 256),
        first_key=min(first_keys) if first_keys else None,
        last_key=max(last_keys) if last_keys else None,
    )


def evaluate_lot_release(
    harvest_lot: str,
    samples: Sequence[LeafDrumSample],
    epoch_config: RuleEpochConfig,
    *,
    masked_count: int = 0,
    future_count: int = 0,
    watermark_ms: int | None = None,
    packing_policy: str = "canonical",
    now_ms: int | None = None,
) -> LotReleaseAssessment:
    """Score one harvest lot through the standalone whole-lot equivalence chain.

    The chain is deliberately the same public pipeline used for a complete
    single-lot submission, so chunking, arrival permutation, and co-loading with
    other lots never alter the reported fermentation degree.
    """
    cfg = epoch_config
    lot_id = str(harvest_lot)
    intake = ingest_trough_batch(list(samples), watermark_ms=watermark_ms)
    active_records = intake.active_records
    profile = fit_polyphenol_profile(active_records, cfg)
    scaled = scale_leaf_records(active_records, profile)
    lot_state = reduce_scaled_samples(scaled, cfg, packing_policy=packing_policy)
    grad_step = accumulate_micro_states([lot_state], cfg, macro_step=0)
    verdict = evaluate_overferm_gate(lot_state, grad_step, cfg)

    active_buckets = [b for b in lot_state.drum_buckets.values() if b.active_count > 0]
    pooled = pool_drum_buckets(lot_id, active_buckets)
    degree, ferm_std, grad_mag = compute_drum_drift_score(pooled)
    threshold = float(cfg.drift_threshold)

    if degree > threshold:
        release_status = "blocked"
        released = False
        reason = "overferm_drift_exceeded"
    elif degree >= WATCH_BAND_RATIO * threshold:
        release_status = "watch"
        released = True
        reason = "drift_watch_band"
    else:
        release_status = "released"
        released = True
        reason = "within_tolerance"

    return LotReleaseAssessment(
        rule_epoch=int(cfg.rule_epoch),
        harvest_lot=lot_id,
        active_count=pooled.active_count,
        masked_count=int(masked_count),
        future_count=int(future_count),
        threshold=threshold,
        fermentation_degree=float(degree),
        ferm_energy_mean=pooled.ferm_energy_mean(),
        ferm_energy_std=float(ferm_std),
        mean_grad_mag=float(grad_mag),
        drift_score=float(degree),
        gate_status=verdict.status.value,
        release_status=release_status,
        released=released,
        reason=reason,
        drum_ids=tuple(sorted(b.drum_id for b in active_buckets)),
        quarantined_drums=tuple(verdict.quarantined_drums),
        drum_assessments=tuple(a.to_dict() for a in verdict.assessments),
        numeric_digest=lot_state.numeric_digest,
        evaluated_at_ms=int(now_ms if now_ms is not None else time.time() * 1000),
        lot_state=lot_state,
    )


def _preferred_drum(assessment: LotReleaseAssessment) -> str | None:
    state = assessment.lot_state
    if state is None:
        return assessment.drum_ids[0] if assessment.drum_ids else None
    best: str | None = None
    best_count = -1
    for drum_id, bucket in state.drum_buckets.items():
        if bucket.active_count > best_count or (bucket.active_count == best_count and (best is None or drum_id < best)):
            best, best_count = drum_id, bucket.active_count
    return best


def _mixed_bundle_scores(released: Sequence[LotReleaseAssessment], threshold: float) -> dict[str, float]:
    states = [a.lot_state for a in released if a.lot_state is not None]
    if not states:
        return {}
    merged = merge_drum_states(states)
    scores: dict[str, float] = {}
    for drum_id, bucket in sorted(merged.drum_buckets.items()):
        if bucket.active_count <= 0:
            continue
        score, _, _ = compute_drum_drift_score(bucket)
        scores[drum_id] = float(score)
    return scores


def plan_packing(
    assessments: Sequence[LotReleaseAssessment],
    *,
    policy: str = "auto",
    available_drums: Sequence[str] | int | str | None = None,
    drum_count: int | None = None,
    drum_capacity: int | None = None,
    packing_mode: str | None = None,
    now_ms: int | None = None,
) -> PackingPlan:
    """Arrange released lots onto drums and explain mixed/separate tradeoffs.

    Mixed roasting packs multiple lots per drum to preserve the line takt and
    uses the fewest drums; separate roasting gives each lot its own drum, which
    removes cross-lot drift coupling and false quarantines but consumes one drum
    per lot. The auto policy picks the arrangement from the measured lot degrees,
    the mixed-bundle counterfactual score, and the available drum pool.
    """
    requested = normalize_packing_policy(policy, packing_mode)
    threshold = float(assessments[0].threshold) if assessments else 1.85
    released = [a for a in assessments if a.released]
    blocked = [a for a in assessments if not a.released]
    released_lots = tuple(a.harvest_lot for a in sorted(released, key=lambda a: a.harvest_lot))
    blocked_lots = tuple(a.harvest_lot for a in sorted(blocked, key=lambda a: a.harvest_lot))
    observed = sorted({d for a in assessments for d in a.drum_ids})
    pool = resolve_drum_pool(available_drums, drum_count=drum_count, observed_drums=observed)
    pool_tuple = tuple(pool or [])
    drum_available = len(pool_tuple) if pool is not None else None
    capacity = None if drum_capacity is None else max(1, int(drum_capacity))

    mixed_scores = _mixed_bundle_scores(released, threshold)
    mixed_max = max(mixed_scores.values(), default=0.0)
    watch_lots = [a.harvest_lot for a in released if a.release_status == "watch"]
    risky_lots = list(watch_lots)
    if mixed_max > WATCH_BAND_RATIO * threshold:
        for drum_id, score in mixed_scores.items():
            if score > WATCH_BAND_RATIO * threshold:
                risky_lots.append(f"bundle:{drum_id}")
    mixed_quarantine_risk = mixed_max > threshold

    lot_count = len(released)
    drums_required_mixed = 0 if lot_count == 0 else (
        (lot_count + capacity - 1) // capacity if capacity is not None else 1
    )
    drums_required_separate = lot_count

    reason_codes: list[str] = []
    fallback_shortage = False
    if requested == "mixed":
        resolved = "mixed"
        reason_codes.append("operator_policy_mixed")
    elif requested == "separate":
        if drum_available is not None and drum_available < drums_required_separate:
            resolved = "mixed"
            fallback_shortage = True
            reason_codes.append("insufficient_drums_separate_fallback_mixed")
        else:
            resolved = "separate"
            reason_codes.append("operator_policy_separate")
    else:  # auto
        if lot_count <= 1:
            resolved = "mixed"
            reason_codes.append("single_released_lot_mixed")
        elif drum_available is not None and drum_available < drums_required_separate:
            resolved = "mixed"
            fallback_shortage = True
            reason_codes.append("drum_shortage_forces_mixed")
        elif watch_lots or mixed_max >= WATCH_BAND_RATIO * threshold:
            resolved = "separate"
            reason_codes.append("risk_isolation_separate")
            if mixed_quarantine_risk:
                reason_codes.append("mixed_bundle_quarantine_risk")
        else:
            resolved = "mixed"
            reason_codes.append("all_lots_within_tolerance")
            reason_codes.append("takt_preserved_mixed")

    assignments: list[DrumAssignment] = []
    drum_groups: dict[str, list[str]] = {}

    # Blocked lots are held out of the rolling line; they never get a release
    # drum assignment for downstream rolling.
    for assessment in sorted(blocked, key=lambda a: a.harvest_lot):
        codes = ["lot_overferm_blocked", assessment.reason]
        assignments.append(
            DrumAssignment(
                harvest_lot=assessment.harvest_lot,
                release_status=assessment.release_status,
                released=False,
                drum_id=None,
                mode=None,
                action="hold_for_rework",
                fermentation_degree=assessment.fermentation_degree,
                reasons=tuple(codes),
            )
        )

    released_sorted = sorted(released, key=lambda a: a.harvest_lot)
    if resolved == "separate":
        used_pool = list(pool_tuple) if pool_tuple else [f"DRUM-{idx:02d}" for idx in range(1, lot_count + 1)]
        free_drums = list(used_pool)
        # Honor each lot's observed preferred drum when it is free and in pool.
        preferred = {a.harvest_lot: _preferred_drum(a) for a in released_sorted}
        ordered = sorted(
            released_sorted,
            key=lambda a: (-(a.lot_state.total_active if a.lot_state else a.active_count), a.harvest_lot),
        )
        assigned_drum: dict[str, str] = {}
        for assessment in ordered:
            pref = preferred[assessment.harvest_lot]
            if pref is not None and pref in free_drums:
                drum_id = pref
            elif free_drums:
                drum_id = free_drums[0]
            else:
                drum_id = f"DRUM-EXTRA-{len(assigned_drum) + 1:02d}"
            if drum_id in free_drums:
                free_drums.remove(drum_id)
            assigned_drum[assessment.harvest_lot] = drum_id
        for assessment in released_sorted:
            drum_id = assigned_drum[assessment.harvest_lot]
            codes = ["separate_roast_one_drum_per_lot", assessment.reason]
            if assessment.release_status == "watch":
                codes.append("watch_band_isolated")
            assignments.append(
                DrumAssignment(
                    harvest_lot=assessment.harvest_lot,
                    release_status=assessment.release_status,
                    released=True,
                    drum_id=drum_id,
                    mode="separate",
                    action="release_to_rolling",
                    fermentation_degree=assessment.fermentation_degree,
                    reasons=tuple(codes),
                )
            )
            drum_groups.setdefault(drum_id, []).append(assessment.harvest_lot)
        reason_codes.append("separate_reduces_false_blocking")
    else:
        # Mixed packing: group lots into drum bins honoring capacity.
        bins: list[list[LotReleaseAssessment]] = []
        for assessment in released_sorted:
            placed = False
            if capacity is not None:
                for bin_lots in bins:
                    if len(bin_lots) < capacity:
                        bin_lots.append(assessment)
                        placed = True
                        break
            if not placed:
                if capacity is None and bins:
                    bins[0].append(assessment)
                else:
                    bins.append([assessment])
        if not bins and released_sorted:
            bins = [released_sorted]
        # Choose each bin's physical drum as the most observed drum among its lots.
        for bin_index, bin_lots in enumerate(bins):
            vote: dict[str, int] = {}
            for assessment in bin_lots:
                state = assessment.lot_state
                if state is not None:
                    for drum_id, bucket in state.drum_buckets.items():
                        vote[drum_id] = vote.get(drum_id, 0) + bucket.active_count
                else:
                    for drum_id in assessment.drum_ids:
                        vote[drum_id] = vote.get(drum_id, 0) + 1
            if vote:
                drum_id = sorted(vote.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            elif pool_tuple:
                drum_id = pool_tuple[min(bin_index, len(pool_tuple) - 1)]
            else:
                drum_id = f"DRUM-MIX-{bin_index + 1:02d}"
            for assessment in bin_lots:
                codes = ["mixed_roast_takt_priority", assessment.reason]
                if fallback_shortage:
                    codes.append("capacity_shortage_mixed_forced")
                if assessment.release_status == "watch":
                    codes.append("watch_band_monitored")
                assignments.append(
                    DrumAssignment(
                        harvest_lot=assessment.harvest_lot,
                        release_status=assessment.release_status,
                        released=True,
                        drum_id=drum_id,
                        mode="mixed",
                        action="release_to_rolling",
                        fermentation_degree=assessment.fermentation_degree,
                        reasons=tuple(codes),
                    )
                )
                drum_groups.setdefault(drum_id, []).append(assessment.harvest_lot)
        reason_codes.append("mixed_keeps_line_takt")

    drum_group_dicts = [
        {
            "drum_id": drum_id,
            "harvest_lots": sorted(lots),
            "lot_count": len(lots),
            "mode": resolved,
            "mixed_bundle_drift_score": mixed_scores.get(drum_id),
            "would_quarantine_under_drum_gate": (
                bool(mixed_scores.get(drum_id, 0.0) > threshold) if drum_id in mixed_scores else False
            ),
        }
        for drum_id, lots in sorted(drum_groups.items())
    ]
    drums_used = len(drum_groups)

    max_lot_degree = max((a.fermentation_degree for a in released), default=0.0)
    tradeoff = {
        "mixed": {
            "drums_used": drums_required_mixed,
            "drums_required": drums_required_mixed,
            "takt": "max: all releasable lots share the minimum drum set",
            "false_block_risk": "higher: cross-lot drift is pooled at the drum gate",
            "mixed_bundle_max_score": mixed_max,
            "quarantine_risk": mixed_quarantine_risk,
        },
        "separate": {
            "drums_required": drums_required_separate,
            "drums_used_if_chosen": drums_required_separate,
            "takt": "lower per drum occupancy but parallelizable",
            "false_block_risk": "minimal: each lot is judged on its own whole-lot degree",
        },
        "threshold": threshold,
        "watch_band": WATCH_BAND_RATIO * threshold,
        "available_drum_count": drum_available,
    }

    explanation = _build_explanation(
        resolved=resolved,
        released_lots=released_lots,
        blocked_lots=blocked_lots,
        threshold=threshold,
        max_lot_degree=max_lot_degree,
        mixed_max=mixed_max,
        drums_used=drums_used,
        drums_mixed=drums_required_mixed,
        drums_separate=drums_required_separate,
        drum_available=drum_available,
        risky_lots=risky_lots,
        fallback_shortage=fallback_shortage,
    )

    return PackingPlan(
        policy=requested,
        resolved_mode=resolved,
        available_drums=pool_tuple,
        available_drum_count=drum_available,
        max_lots_per_drum=capacity,
        released_lots=released_lots,
        blocked_lots=blocked_lots,
        assignments=tuple(assignments),
        drum_groups=tuple(drum_group_dicts),
        drums_used=drums_used,
        drums_required_mixed=drums_required_mixed,
        drums_required_separate=drums_required_separate,
        mixed_bundle_scores={k: round(v, 12) for k, v in mixed_scores.items()},
        reason_codes=tuple(dict.fromkeys(reason_codes)),
        explanation=explanation,
        tradeoff=tradeoff,
        created_at_ms=int(now_ms if now_ms is not None else time.time() * 1000),
    )


def _build_explanation(
    *,
    resolved: str,
    released_lots: tuple[str, ...],
    blocked_lots: tuple[str, ...],
    threshold: float,
    max_lot_degree: float,
    mixed_max: float,
    drums_used: int,
    drums_mixed: int,
    drums_separate: int,
    drum_available: int | None,
    risky_lots: list[str],
    fallback_shortage: bool,
) -> str:
    parts: list[str] = []
    if blocked_lots:
        parts.append(
            f"采批 {', '.join(blocked_lots)} 发酵度超过阈值 {threshold:.2f}，判定拦截并转入返工/隔离，"
            "不进入揉捻。"
        )
    if not released_lots:
        parts.append("没有放行采批，本排程不向揉捻线送料。")
        return "".join(parts)

    parts.append(
        f"放行采批 {', '.join(released_lots)} 的独立整批发酵度最高为 {max_lot_degree:.4f}（阈值 {threshold:.2f}），"
        "各采批结果与单独整批处理完全一致，不受混筒或乱序拆分影响。"
    )
    if resolved == "mixed":
        if fallback_shortage:
            parts.append(
                f"车间可用滚筒仅 {drum_available} 台，少于分炒所需 {drums_separate} 台，"
                f"系统安排混炒（{drums_used} 台滚筒）以守住节拍；混筒聚合最高漂移分 {mixed_max:.4f}，"
                "对高风险采批保持关注。"
            )
        else:
            parts.append(
                f"各放行采批处于容忍区间，系统安排混炒：仅需 {drums_mixed} 组滚筒即可完成拼箱，"
                "守住生产节拍；混筒聚合最高漂移分 "
                f"{mixed_max:.4f}（阈值 {threshold:.2f}），不会因跨采批混合误拦正常茶青。"
            )
    else:
        parts.append(
            f"存在风险耦合（{', '.join(risky_lots) if risky_lots else '高漂移区间'}），"
            f"混炒会把不同采批的漂移聚合到同一滚筒，可能使正常采批被连带误拦；"
            f"当前可用滚筒 {drum_available if drum_available is not None else drums_separate} 台，"
            f"足够分炒，系统安排每采批单独占用一台（共 {drums_separate} 台、实际使用 {drums_used} 台），"
            "以多占滚筒为代价换取最少误拦。"
        )
    return "".join(parts)


def build_narrative_scenario() -> tuple[list[LeafDrumSample], int]:
    """Deterministic morning-dew + noon-sun mixed-drum verification scenario."""
    import random

    base_ts = 1_710_000_000_000
    watermark_ms = base_ts + 120_000
    rng = random.Random(20261211)
    samples: list[LeafDrumSample] = []
    # 晨露叶：同筒但氧化/温升/加压梯度显著偏高，整批发酵度越线 -> 拦截。
    for i in range(16):
        samples.append(
            LeafDrumSample(
                harvest_lot="LOT-MORNING-DEW",
                drum_id="DRUM-01",
                ts_ms=base_ts + i * 1000,
                ox_index=1e8 + i * 0.6 + rng.uniform(-0.3, 0.3),
                moisture_pct=rng.uniform(66.0, 70.0),
                drum_temp_c=rng.uniform(252.0, 272.0),
                press_kpa=rng.uniform(60.0, 74.0),
                grad_ox=rng.uniform(3.2, 4.0),
                grad_press=rng.uniform(2.5, 3.1),
            )
        )
    # 午晒叶：表型正常，单独整批发酵度远低于阈值 -> 必须放行。
    for i in range(16):
        samples.append(
            LeafDrumSample(
                harvest_lot="LOT-NOON-SUN",
                drum_id="DRUM-01",
                ts_ms=base_ts + 30_000 + i * 1000,
                ox_index=1e8 + rng.uniform(-0.4, 0.4),
                moisture_pct=rng.uniform(57.0, 61.0),
                drum_temp_c=rng.uniform(214.0, 222.0),
                press_kpa=rng.uniform(38.0, 46.0),
                grad_ox=rng.uniform(-0.1, 0.3),
                grad_press=rng.uniform(-0.15, 0.25),
            )
        )
    # 空槽、清筒与未来（迟到）样本：全部零贡献、不计入采批发酵度。
    samples.extend(
        [
            LeafDrumSample(
                "LOT-MORNING-DEW", "DRUM-01", base_ts + 500, 1e8 + 999.0, 68.0, 280.0, 80.0, 50.0, -40.0,
                purge_cycle=True,
            ),
            LeafDrumSample(
                "LOT-NOON-SUN", "DRUM-01", base_ts + 600, -9999.0, 60.0, 215.0, 40.0, 10.0, 10.0,
            ),
            LeafDrumSample(
                "LOT-NOON-SUN", "DRUM-02", base_ts + 700, 1e8 + 12.0, 59.0, 218.0, 42.0, 0.2, 0.1,
                empty_trough=True,
            ),
            LeafDrumSample(
                "LOT-MORNING-DEW", "DRUM-01", watermark_ms + 60_000, 1e8 + 500.0, 30.0, 280.0, 90.0, 9.0, 9.0,
            ),
        ]
    )
    return samples, watermark_ms

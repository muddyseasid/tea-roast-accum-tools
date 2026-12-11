from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any, Sequence

from tea_roast_accum.drum_batch_merge.api import (
    empty_merged_state,
    merge_drum_states,
    reduce_gradient_only_state,
    reduce_scaled_samples,
    retract_batch_delta,
)
from tea_roast_accum.drum_batch_merge.types import BatchMergeDelta, MergedDrumState
from tea_roast_accum.leaf_trough_intake.api import advance_watermark, ingest_trough_batch
from tea_roast_accum.leaf_trough_intake.types import LeafDrumSample
from tea_roast_accum.lot_release.api import (
    build_narrative_scenario,
    evaluate_lot_release,
    normalize_packing_policy,
    plan_packing,
)
from tea_roast_accum.lot_release.types import LotReleaseAssessment, PackingPlan
from tea_roast_accum.overferm_drift_gate.api import evaluate_overferm_gate
from tea_roast_accum.overferm_drift_gate.types import OverfermBatchVerdict
from tea_roast_accum.polyphenol_scaler.api import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roast_equiv_probe.api import (
    generate_synthetic_tea_samples,
    run_streaming_benchmark,
    verify_five_regime_parity,
)
from tea_roast_accum.roll_press_accum.api import RollPressAccumulatorBank
from tea_roast_accum.tea_epoch_ledger.api import TeaEpochLedger
from tea_roast_accum.tea_epoch_ledger.types import EpochConflictError, RuleEpochConfig


def _payload_digest(batch_key: str, samples: Sequence[LeafDrumSample | dict[str, Any]]) -> str:
    import hashlib

    rows = [item.to_dict() if isinstance(item, LeafDrumSample) else dict(item) for item in samples]
    rows.sort(key=lambda r: (str(r.get("harvest_lot", "")), str(r.get("drum_id", "")), int(r.get("ts_ms", 0))))
    raw = json.dumps({"batch_key": batch_key, "samples": rows}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TeaRoastOrchestrator:
    """End-to-end coordinator wiring all tea fixation and rolling alignment modules.

    The batch interface is lot-centric: every ``harvest_lot`` gets a fermentation
    degree computed from its canonical whole-lot sample union (identical to a
    standalone whole-lot run regardless of sharding, ordering, or drum mixing).
    Only released lots feed the rolling-press accumulator, and the packing
    planner arranges mixed vs separate drum use with an explicit rationale.
    """

    def __init__(self, db_path: str = ":memory:", max_retained_deltas: int = 64) -> None:
        self._ledger = TeaEpochLedger(db_path=db_path)
        active = self._ledger.get_active_epoch()
        self._bank = RollPressAccumulatorBank(initial_epoch=active.rule_epoch)
        self._epoch_states: dict[int, MergedDrumState] = {active.rule_epoch: empty_merged_state(active.rule_epoch)}
        self._deltas: OrderedDict[str, BatchMergeDelta] = OrderedDict()
        self._max_retained_deltas = max(4, int(max_retained_deltas))
        self._watermark_ms: int = int(self._ledger.get_meta("watermark_ms", "0") or 0)
        self._chain_digest: str = self._ledger.get_meta("chain_digest", "genesis") or "genesis"
        self._future_quarantined_total: int = int(self._ledger.get_meta("future_quarantined_total", "0") or 0)
        self._last_verdict: OverfermBatchVerdict | None = None
        self._last_parity_delta: float = 0.0
        self._last_lot_releases: list[LotReleaseAssessment] = []
        self._last_plan: PackingPlan | None = None
        self._last_plan_dict: dict[str, Any] | None = self._load_last_plan_meta()
        # Hot in-process mirror of the durable tea_sample_store union:
        # (rule_epoch, harvest_lot) -> {canonical_key: LeafDrumSample}.
        # Lazily rebuilt from SQLite after restart and invalidated on retraction.
        self._lot_sample_cache: dict[tuple[int, str], dict[str, LeafDrumSample]] = {}
        # Serializes the check-then-commit batch critical section so concurrent
        # retries in the threaded HTTP server apply each batch exactly once and
        # observe identical lot release results.
        self._submit_lock = threading.RLock()

    def _load_last_plan_meta(self) -> dict[str, Any] | None:
        raw = self._ledger.get_meta("last_packing_plan")
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except (json.JSONDecodeError, ValueError):
            return None

    @property
    def ledger(self) -> TeaEpochLedger:
        return self._ledger

    def close(self) -> None:
        self._ledger.close()

    def _active_state(self, epoch: int, packing_policy: str = "canonical") -> MergedDrumState:
        if epoch not in self._epoch_states:
            self._epoch_states[epoch] = empty_merged_state(epoch, packing_policy=packing_policy)
        return self._epoch_states[epoch]

    def _remember_delta(self, delta: BatchMergeDelta) -> None:
        self._deltas[delta.batch_key] = delta
        while len(self._deltas) > self._max_retained_deltas:
            self._deltas.popitem(last=False)

    def _load_lot_samples(self, epoch: int, harvest_lot: str) -> list[LeafDrumSample]:
        """Load the durable canonical sample union of one lot (active rows only)."""
        cache_key = (int(epoch), str(harvest_lot))
        cached = self._lot_sample_cache.get(cache_key)
        if cached is None:
            rows = self._ledger.load_lot_sample_payloads(epoch, harvest_lot)
            cached = {
                f"{row['payload'].get('harvest_lot', harvest_lot)}|"
                f"{row['payload'].get('drum_id', '')}|{row['payload'].get('ts_ms', 0)}":
                LeafDrumSample.from_dict(row["payload"])
                for row in rows if row["active"]
            }
            self._lot_sample_cache[cache_key] = cached
        return list(cached.values())

    def _evaluate_lots(
        self,
        epoch_cfg: RuleEpochConfig,
        lot_ids: Sequence[str],
        batch_key: str,
        packing_policy: str,
    ) -> list[LotReleaseAssessment]:
        """Recompute lot releases from the durable whole-lot sample union."""
        counts = self._ledger.list_lot_sample_counts(epoch_cfg.rule_epoch)
        assessments: list[LotReleaseAssessment] = []
        release_rows: list[tuple[int, str, str, str]] = []
        for lot_id in sorted({str(lot) for lot in lot_ids if str(lot)}):
            samples = self._load_lot_samples(epoch_cfg.rule_epoch, lot_id)
            if not samples:
                # A retraction removed the lot's last samples: drop its stale row.
                self._ledger.delete_lot_release(epoch_cfg.rule_epoch, lot_id)
                self._lot_sample_cache.pop((epoch_cfg.rule_epoch, lot_id), None)
                continue
            lot_counts = counts.get(lot_id, {"active": len(samples), "masked": 0, "future": 0})
            assessment = evaluate_lot_release(
                lot_id,
                samples,
                epoch_cfg,
                masked_count=int(lot_counts.get("masked", 0)),
                future_count=int(lot_counts.get("future", 0)),
                watermark_ms=self._watermark_ms,
                packing_policy=packing_policy,
            )
            release_rows.append((
                epoch_cfg.rule_epoch, lot_id, batch_key,
                json.dumps(assessment.to_dict(), ensure_ascii=False, sort_keys=True),
            ))
            assessments.append(assessment)
        self._ledger.upsert_lot_releases_many(release_rows)
        return assessments

    def _build_release_envelope(
        self,
        batch_key: str,
        epoch_cfg: RuleEpochConfig,
        assessments: Sequence[LotReleaseAssessment],
        packing_policy: str,
        available_drums: Any,
        drum_count: int | None,
        drum_capacity: int | None,
        packing_mode: str | None,
        gated_grad_step: Any,
    ) -> dict[str, Any]:
        plan = plan_packing(
            assessments,
            policy=normalize_packing_policy(packing_policy, packing_mode),
            available_drums=available_drums,
            drum_count=drum_count,
            drum_capacity=drum_capacity,
            packing_mode=packing_mode,
        )
        lot_dicts = [a.to_dict() for a in assessments]
        released_lots = [a.harvest_lot for a in assessments if a.released]
        blocked_lots = [a.harvest_lot for a in assessments if not a.released]
        envelope = {
            "packing_policy": packing_policy,
            "packing_mode": plan.policy,
            "lot_releases": lot_dicts,
            "lots": lot_dicts,
            "lot_release_map": {item["harvest_lot"]: item for item in lot_dicts},
            "lot_results": lot_dicts,
            "release_summary": {
                "released_lots": released_lots,
                "blocked_lots": blocked_lots,
                "released_count": len(released_lots),
                "blocked_count": len(blocked_lots),
                "all_released": len(blocked_lots) == 0 and len(assessments) > 0,
            },
            "packing_plan": plan.to_dict(),
            "release_plan": plan.to_dict(),
            "packing": plan.to_dict(),
            "schedule": plan.to_dict(),
            "rolling_gate": {
                "policy": "released_lots_only",
                "included_lots": released_lots,
                "excluded_lots": blocked_lots,
                "grad_step": gated_grad_step.to_dict(),
            },
        }
        self._last_lot_releases = list(assessments)
        self._last_plan = plan
        self._last_plan_dict = plan.to_dict()
        self._ledger.set_meta("last_packing_plan", json.dumps(self._last_plan_dict, ensure_ascii=False, sort_keys=True))
        return envelope

    def submit_batch(
        self, batch_key: str, raw_samples: Sequence[LeafDrumSample | dict[str, Any]],
        watermark_ms: int | None = None, micro_batch_size: int = 4,
        retract_keys: Sequence[str] = (), packing_policy: str = "canonical",
        available_drums: Sequence[str] | int | str | None = None,
        drum_count: int | None = None,
        drum_capacity: int | None = None,
        packing_mode: str | None = None,
    ) -> dict[str, Any]:
        """Ingest, scale, merge, judge per-lot release, gate rolling, and checkpoint."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be a non-empty string")

        with self._submit_lock:
            active_cfg: RuleEpochConfig = self._ledger.get_active_epoch()
            epoch = active_cfg.rule_epoch

            existing = self._ledger.find_commit(batch_key)
            if existing is not None:
                return self._replay_committed_batch(batch_key, existing)

            state = self._active_state(epoch, packing_policy=packing_policy)
            retracted_now: list[str] = []
            retracted_lots: set[str] = set()
            for r_key in retract_keys:
                delta = self._deltas.get(r_key)
                legacy_applied = False
                if delta is not None and delta.rule_epoch == epoch and self._ledger.mark_retracted(r_key):
                    state = retract_batch_delta(state, delta)
                    legacy_applied = True
                elif delta is None and self._ledger.mark_retracted(r_key):
                    # Retry/retraction after a process restart: the in-memory
                    # delta is gone, but the durable lot store can still retract.
                    legacy_applied = True
                if legacy_applied:
                    retracted_now.append(r_key)
                    retract_info = self._ledger.retract_batch_samples(r_key)
                    retracted_lots.update(retract_info.get("lots", []))
                    # Mirror reference-counted deletion in the in-process union cache.
                    for lot_id in retract_info.get("lots", []):
                        cache = self._lot_sample_cache.get((epoch, lot_id))
                        if cache is not None:
                            for canonical_key in retract_info.get("removed_keys", []):
                                cache.pop(canonical_key, None)

            effective_wm = None if watermark_ms is None else advance_watermark(self._watermark_ms, int(watermark_ms))
            intake = ingest_trough_batch(raw_samples, watermark_ms=effective_wm)
            self._watermark_ms = advance_watermark(self._watermark_ms, intake.watermark_ms)
            self._future_quarantined_total += len(intake.future_quarantined)

            valid_plus_masked = intake.active_records + intake.masked_records
            scaled = scale_leaf_records(valid_plus_masked, fit_polyphenol_profile(valid_plus_masked, active_cfg))
            step_sz = max(1, int(micro_batch_size))
            micro_states = [
                reduce_scaled_samples(scaled[i : i + step_sz], active_cfg, packing_policy=packing_policy)
                for i in range(0, len(scaled), step_sz)
            ]
            batch_state = merge_drum_states(micro_states) if micro_states else empty_merged_state(epoch, packing_policy)
            # The micro-merged state is exactly the batch's canonical reduction
            # (integer merge is associative/commutative), so reuse it as the
            # reversible retraction delta instead of reducing the samples twice.
            self._remember_delta(
                BatchMergeDelta(batch_key=batch_key, rule_epoch=epoch, state=batch_state)
            )

            # Durable canonical sample store: the union of a harvest lot across
            # shards/retries/restarts is what makes lot degrees whole-batch-equivalent.
            self._persist_intake_samples(batch_key, epoch, intake)

            new_state = merge_drum_states([state, batch_state])
            self._epoch_states[epoch] = new_state

            touched_lots = {rec.sample.harvest_lot for rec in intake.active_records}
            lot_ids = sorted(touched_lots | retracted_lots)
            lot_assessments = self._evaluate_lots(active_cfg, lot_ids, batch_key, packing_policy)
            released_lot_ids = {a.harvest_lot for a in lot_assessments if a.released}

            # Only released lots may proceed to the rolling-press gradient bank.
            # The bank consumes exact gradient micro totals only, so use the
            # lightweight gradient-only reduction.
            gated_scaled = [
                item for item in scaled
                if item.active and item.harvest_lot in released_lot_ids
            ]
            gated_state = (
                reduce_gradient_only_state(gated_scaled, active_cfg, packing_policy=packing_policy)
                if gated_scaled else empty_merged_state(epoch, packing_policy)
            )
            grad_step = self._bank.ingest_merged_state(gated_state, active_cfg, finalize_step=True)
            verdict = evaluate_overferm_gate(new_state, grad_step, active_cfg, previous_chain_digest=self._chain_digest)
            self._chain_digest = verdict.reconcile_chain_digest
            self._last_verdict = verdict

            envelope = self._build_release_envelope(
                batch_key, active_cfg, lot_assessments, packing_policy,
                available_drums, drum_count, drum_capacity, packing_mode, grad_step,
            )
            self._ledger.set_meta_many({
                "watermark_ms": str(self._watermark_ms),
                "chain_digest": self._chain_digest,
                "future_quarantined_total": str(self._future_quarantined_total),
            })

            commit_rec, was_replayed = self._ledger.record_commit(
                batch_key=batch_key, rule_epoch=epoch, payload_digest=_payload_digest(batch_key, raw_samples),
                merged_digest=new_state.numeric_digest, active_count=len(intake.active_records),
                masked_count=len(intake.masked_records), future_count=len(intake.future_quarantined),
            )
            snapshot = self._ledger.record_snapshot(
                rule_epoch=epoch, batch_key=batch_key, active_count=new_state.total_active,
                ox_mean=new_state.global_ox_mean(), grad_norm=grad_step.clipped_norm,
                drift_status=verdict.status.value, quarantined_drums=verdict.quarantined_drums,
                watermark_ms=self._watermark_ms,
            )
            # Persist the release envelope last; concurrent/restart retries replay
            # the exact same lot decisions and arrangement.
            self._ledger.put_batch_release(
                batch_key, epoch, json.dumps(envelope, ensure_ascii=False, sort_keys=True)
            )

            return {
                "batch_key": commit_rec.batch_key, "idempotent_replay": was_replayed, "rule_epoch": epoch,
                "packing_policy": packing_policy, "retracted_batches": retracted_now,
                "watermark_ms": self._watermark_ms,
                "intake": intake.to_summary_dict(), "merged": new_state.to_dict(),
                "grad_step": grad_step.to_dict(), "verdict": verdict.to_dict(),
                "snapshot_id": snapshot.snapshot_id,
                **envelope,
            }

    def _persist_intake_samples(self, batch_key: str, epoch: int, intake: Any) -> None:
        rows: list[dict[str, Any]] = []
        for record in (*intake.active_records, *intake.masked_records, *intake.future_quarantined):
            key = record.canonical_key
            canonical_key = f"{key[0]}|{key[1]}|{key[2]}"
            rows.append({
                "rule_epoch": epoch,
                "canonical_key": canonical_key,
                "batch_key": batch_key,
                "harvest_lot": record.sample.harvest_lot,
                "drum_id": record.sample.drum_id,
                "ts_ms": record.sample.ts_ms,
                "active": bool(record.active),
                "mask_reason": record.mask_reason.value,
                "payload_json": json.dumps(record.sample.to_dict(), ensure_ascii=False, sort_keys=True),
            })
        self._ledger.store_batch_samples(rows)
        # Mirror active rows into the in-process whole-lot union cache so the
        # lot recomputation hot path avoids SQL/JSON reloads on every shard.
        for record in intake.active_records:
            key = record.canonical_key
            canonical_key = f"{key[0]}|{key[1]}|{key[2]}"
            cache_key = (epoch, record.sample.harvest_lot)
            cache = self._lot_sample_cache.get(cache_key)
            if cache is None:
                # First touch of this lot in the process (e.g. after restart or
                # after a replay-only batch): seed the cache from the durable
                # union, which now also contains the rows just written.
                self._load_lot_samples(epoch, record.sample.harvest_lot)
                cache = self._lot_sample_cache[cache_key]
            cache.setdefault(canonical_key, record.sample)

    def _replay_committed_batch(self, batch_key: str, existing: Any) -> dict[str, Any]:
        envelope = self._ledger.get_batch_release(batch_key) or {}
        response: dict[str, Any] = {
            "batch_key": batch_key,
            "idempotent_replay": True,
            "rule_epoch": existing.rule_epoch,
            "merged_digest": existing.merged_digest,
            "active_count": existing.active_count,
            "masked_count": existing.masked_count,
            "future_quarantined_count": existing.future_count,
            "retracted": existing.retracted,
            "watermark_ms": self._watermark_ms,
        }
        if envelope:
            response.update(envelope)
            response.setdefault("idempotent_replay", True)
        return response

    def register_new_epoch(
        self, expected_epoch: int, recipe_name: str, variance_floor: float = 1e-9,
        scale_clip: float = 8.0, grad_clip_norm: float = 2.5, decay_rate: float = 0.95,
        drift_threshold: float = 1.85, weight_temp: float = 1.0, note: str = "",
    ) -> dict[str, Any]:
        """Register and activate a new rule epoch while isolating prior accumulators."""
        cfg = self._ledger.register_epoch(
            expected_epoch=expected_epoch, recipe_name=recipe_name, variance_floor=variance_floor,
            scale_clip=scale_clip, grad_clip_norm=grad_clip_norm, decay_rate=decay_rate,
            drift_threshold=drift_threshold, weight_temp=weight_temp, note=note,
        )
        isolated = self._bank.activate_epoch(cfg.rule_epoch)
        self._epoch_states[cfg.rule_epoch] = empty_merged_state(cfg.rule_epoch)
        self._last_lot_releases = []
        self._last_plan = None
        self._last_plan_dict = None
        return {"active_epoch": cfg.rule_epoch, "isolated_epochs": isolated, "config": cfg.to_dict()}

    def rollback_epoch(self, expected_epoch: int, target_epoch: int, reason: str = "operator-rollback") -> dict[str, Any]:
        """Roll back to target_epoch with optimistic lock and isolate stale accumulators."""
        outcome = self._ledger.rollback_to_epoch(expected_epoch, target_epoch, reason=reason)
        isolated = self._bank.activate_epoch(outcome.active_epoch)
        self._active_state(outcome.active_epoch)
        self._last_lot_releases = []
        self._last_plan = None
        self._last_plan_dict = self._load_last_plan_meta()
        payload = outcome.to_dict()
        payload["bank_isolated_epochs"] = isolated
        return payload

    def get_health(self) -> dict[str, Any]:
        s = self._ledger.summary()
        return {
            "status": "ok", "service": "tea-roast-accum", "active_epoch": s["active_epoch"],
            "recipe_name": s["recipe_name"], "commits": s["commit_count"], "watermark_ms": self._watermark_ms,
            "lot_release_count": len(self._ledger.list_lot_releases(s["active_epoch"])),
        }

    def get_ledger_view(self, limit: int = 20) -> dict[str, Any]:
        return {
            "summary": self._ledger.summary(),
            "active_epoch": self._ledger.get_active_epoch().to_dict(),
            "epochs": [e.to_dict() for e in self._ledger.list_epochs()],
            "commits": [c.to_dict() for c in self._ledger.list_commits(limit=limit)],
            "snapshots": [s.to_dict() for s in self._ledger.list_snapshots(limit=limit)],
        }

    def get_lot_release_view(self) -> dict[str, Any]:
        """Return the durable per-harvest-lot fermentation/release view and plan."""
        active = self._ledger.get_active_epoch()
        lots = self._ledger.list_lot_releases(active.rule_epoch)
        plan = self._last_plan_dict
        if plan is None:
            raw = self._ledger.get_meta("last_packing_plan")
            plan = json.loads(raw) if raw else None
        return {
            "active_epoch": active.rule_epoch,
            "recipe_name": active.recipe_name,
            "watermark_ms": self._watermark_ms,
            "lot_count": len(lots),
            "lots": lots,
            "lot_releases": lots,
            "packing_plan": plan,
        }

    def get_audit_view(self) -> dict[str, Any]:
        active = self._ledger.get_active_epoch()
        lot_view = self.get_lot_release_view()
        return {
            "active_epoch": active.rule_epoch, "recipe_name": active.recipe_name,
            "watermark_ms": self._watermark_ms, "future_quarantined_total": self._future_quarantined_total,
            "reconcile_chain_digest": self._chain_digest, "last_parity_max_delta": self._last_parity_delta,
            "merged_state": self._active_state(active.rule_epoch).to_dict(),
            "verdict": None if self._last_verdict is None else self._last_verdict.to_dict(),
            "lot_releases": lot_view["lot_releases"],
            "packing_plan": lot_view["packing_plan"],
            "accumulator_slots": self._bank.snapshot_all_slots(),
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute full synthetic tea fixation and rolling pipeline with parity check."""
        cfg = self._ledger.get_active_epoch()
        samples, wm = generate_synthetic_tea_samples(count=48, seed=9914)
        parity = verify_five_regime_parity(samples, cfg, watermark_ms=wm, micro_batch_size=6)
        self._last_parity_delta = parity.max_abs_delta
        res = self.submit_batch("demo-shift-01", samples, watermark_ms=wm, micro_batch_size=6)
        return {
            "service": "tea-roast-accum", "active_epoch": cfg.rule_epoch,
            "parity_passed": parity.passed, "parity_max_abs_delta": parity.max_abs_delta,
            "masked_zero_contribution_ok": parity.masked_zero_contribution_ok,
            "retraction_exact_ok": parity.retraction_exact_ok, "watermark_ms": res["watermark_ms"],
            "intake": res["intake"], "verdict_status": res["verdict"]["status"],
            "quarantined_drums": res["verdict"]["quarantined_drums"],
            "healthy_drums": res["verdict"]["healthy_drums"],
            "lot_release_summary": res["release_summary"],
            "packing_plan_mode": res["packing_plan"]["resolved_mode"],
            "checkpoint_digest": res["merged"]["numeric_digest"],
        }

    def run_lot_scenario(self) -> dict[str, Any]:
        """Run the morning-dew/noon-sun mixed-drum narrative with split-order parity."""
        cfg = self._ledger.get_active_epoch()
        samples, wm = build_narrative_scenario()
        mixed = self.submit_batch(
            "lot-narrative-mixed", samples, watermark_ms=wm, micro_batch_size=4,
            available_drums=["DRUM-01", "DRUM-02", "DRUM-03", "DRUM-04"],
        )

        # Whole-lot standalone oracle for the normal noon-sun lot.
        sun_samples = [s for s in samples if isinstance(s, LeafDrumSample) and s.harvest_lot == "LOT-NOON-SUN"]
        sun_active = [s for s in sun_samples if not s.purge_cycle and not s.empty_trough
                      and s.ox_index != -9999.0 and s.ts_ms <= wm]
        reference = evaluate_lot_release("LOT-NOON-SUN", sun_active, cfg, watermark_ms=wm)

        # Split the same lot into four shuffled chunks delivered as separate keys.
        import random

        rng = random.Random(4242)
        shuffled = list(sun_active)
        rng.shuffle(shuffled)
        chunk_orch = TeaRoastOrchestrator(":memory:")
        try:
            for idx, chunk in enumerate([shuffled[i::4] for i in range(4)]):
                chunk_orch.submit_batch(
                    f"lot-sun-chunk-{idx}", chunk, watermark_ms=wm, micro_batch_size=2,
                    available_drums=2,
                )
            chunk_view = chunk_orch.get_lot_release_view()
            chunk_degree = next(
                lot["fermentation_degree"] for lot in chunk_view["lots"]
                if lot["harvest_lot"] == "LOT-NOON-SUN"
            )
        finally:
            chunk_orch.close()
        max_delta = abs(chunk_degree - reference.fermentation_degree)

        return {
            "service": "tea-roast-accum",
            "scenario": "morning-dew-and-noon-sun-mixed-drum",
            "watermark_ms": wm,
            "mixed_submission": {
                "batch_key": mixed["batch_key"],
                "intake": mixed["intake"],
                "lot_releases": mixed["lot_releases"],
                "release_summary": mixed["release_summary"],
                "packing_plan": mixed["packing_plan"],
                "rolling_gate": mixed["rolling_gate"],
                "legacy_drum_verdict": mixed["verdict"],
            },
            "split_order_equivalence": {
                "lot": "LOT-NOON-SUN",
                "whole_lot_fermentation_degree": reference.fermentation_degree,
                "shuffled_chunked_fermentation_degree": chunk_degree,
                "max_abs_delta": max_delta,
                "passed": max_delta <= 1e-12,
            },
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay five-regime parity, idempotent retry, retraction, and epoch rollback."""
        cfg = self._ledger.get_active_epoch()
        samples, wm = generate_synthetic_tea_samples(count=40, seed=2026)
        parity = verify_five_regime_parity(samples, cfg, watermark_ms=wm, micro_batch_size=4)
        self._last_parity_delta = parity.max_abs_delta

        first = self.submit_batch("fault-b01", samples[:20], watermark_ms=wm, micro_batch_size=4)
        replay = self.submit_batch("fault-b01", samples[:20], watermark_ms=wm, micro_batch_size=4)
        second = self.submit_batch("fault-b02", samples[20:], watermark_ms=wm, micro_batch_size=4, retract_keys=["fault-b01"])

        cur_ep = self._ledger.get_active_epoch().rule_epoch
        new_ep = int(self.register_new_epoch(cur_ep, "autumn-oolong-v2", drift_threshold=1.55, grad_clip_norm=1.8)["active_epoch"])
        conflict_caught = False
        try:
            self.rollback_epoch(expected_epoch=cur_ep, target_epoch=cur_ep, reason="stale-lock")
        except EpochConflictError:
            conflict_caught = True
        rolled = self.rollback_epoch(expected_epoch=new_ep, target_epoch=cur_ep, reason="fault-replay-rollback")
        return {
            "parity_passed": parity.passed, "parity_max_abs_delta": parity.max_abs_delta,
            "digest_all_equal": parity.digest_all_equal, "masked_zero_contribution_ok": parity.masked_zero_contribution_ok,
            "retraction_exact_ok": parity.retraction_exact_ok, "idempotent_replay_verified": bool(replay["idempotent_replay"]),
            "late_retraction_applied": second["retracted_batches"] == ["fault-b01"],
            "optimistic_lock_conflict_caught": conflict_caught,
            "rollback_active_epoch": rolled["active_epoch"], "isolated_epochs": rolled["isolated_epochs"],
            "first_snapshot_id": first["snapshot_id"],
            "lot_release_count_after_replay": len(replay.get("lot_releases", [])),
        }

    def run_benchmark(self, items_total: int = 400, batches: int = 10) -> dict[str, Any]:
        return run_streaming_benchmark(self._ledger.get_active_epoch(), items_total=items_total, batches=batches).to_dict()

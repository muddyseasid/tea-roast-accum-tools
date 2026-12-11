from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Any, Sequence

from tea_roast_accum.drum_batch_merge.api import (
    build_batch_delta,
    empty_merged_state,
    merge_drum_states,
    reduce_scaled_samples,
    retract_batch_delta,
)
from tea_roast_accum.drum_batch_merge.types import BatchMergeDelta, MergedDrumState
from tea_roast_accum.leaf_trough_intake.api import advance_watermark, ingest_trough_batch
from tea_roast_accum.leaf_trough_intake.types import LeafDrumSample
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
    rows = [item.to_dict() if isinstance(item, LeafDrumSample) else dict(item) for item in samples]
    rows.sort(key=lambda r: (str(r.get("harvest_lot", "")), str(r.get("drum_id", "")), int(r.get("ts_ms", 0))))
    raw = json.dumps({"batch_key": batch_key, "samples": rows}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TeaRoastOrchestrator:
    """End-to-end coordinator wiring all 7 tea fixation and rolling alignment modules."""

    def __init__(self, db_path: str = ":memory:", max_retained_deltas: int = 64) -> None:
        self._ledger = TeaEpochLedger(db_path=db_path)
        active = self._ledger.get_active_epoch()
        self._bank = RollPressAccumulatorBank(initial_epoch=active.rule_epoch)
        self._epoch_states: dict[int, MergedDrumState] = {active.rule_epoch: empty_merged_state(active.rule_epoch)}
        self._deltas: OrderedDict[str, BatchMergeDelta] = OrderedDict()
        self._max_retained_deltas = max(4, int(max_retained_deltas))
        self._watermark_ms: int = 0
        self._chain_digest: str = "genesis"
        self._last_verdict: OverfermBatchVerdict | None = None
        self._last_parity_delta: float = 0.0
        self._future_quarantined_total: int = 0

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

    def submit_batch(
        self, batch_key: str, raw_samples: Sequence[LeafDrumSample | dict[str, Any]],
        watermark_ms: int | None = None, micro_batch_size: int = 4,
        retract_keys: Sequence[str] = (), packing_policy: str = "canonical",
    ) -> dict[str, Any]:
        """Ingest, scale, merge, accumulate, judge drift, and checkpoint a tea drum batch."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be a non-empty string")
        active_cfg: RuleEpochConfig = self._ledger.get_active_epoch()
        epoch = active_cfg.rule_epoch

        existing = self._ledger.find_commit(batch_key)
        if existing is not None:
            return {
                "batch_key": batch_key, "idempotent_replay": True, "rule_epoch": existing.rule_epoch,
                "merged_digest": existing.merged_digest, "active_count": existing.active_count,
                "masked_count": existing.masked_count, "future_quarantined_count": existing.future_count,
                "retracted": existing.retracted, "watermark_ms": self._watermark_ms,
            }

        state = self._active_state(epoch, packing_policy=packing_policy)
        retracted_now: list[str] = []
        for r_key in retract_keys:
            delta = self._deltas.get(r_key)
            if delta is not None and delta.rule_epoch == epoch and self._ledger.mark_retracted(r_key):
                state = retract_batch_delta(state, delta)
                retracted_now.append(r_key)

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
        self._remember_delta(build_batch_delta(batch_key, scaled, active_cfg, packing_policy=packing_policy))

        new_state = merge_drum_states([state, batch_state])
        self._epoch_states[epoch] = new_state
        grad_step = self._bank.ingest_merged_state(batch_state, active_cfg, finalize_step=True)
        verdict = evaluate_overferm_gate(new_state, grad_step, active_cfg, previous_chain_digest=self._chain_digest)
        self._chain_digest = verdict.reconcile_chain_digest
        self._last_verdict = verdict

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
        return {
            "batch_key": commit_rec.batch_key, "idempotent_replay": was_replayed, "rule_epoch": epoch,
            "packing_policy": packing_policy, "retracted_batches": retracted_now, "watermark_ms": self._watermark_ms,
            "intake": intake.to_summary_dict(), "merged": new_state.to_dict(),
            "grad_step": grad_step.to_dict(), "verdict": verdict.to_dict(), "snapshot_id": snapshot.snapshot_id,
        }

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
        return {"active_epoch": cfg.rule_epoch, "isolated_epochs": isolated, "config": cfg.to_dict()}

    def rollback_epoch(self, expected_epoch: int, target_epoch: int, reason: str = "operator-rollback") -> dict[str, Any]:
        """Roll back to target_epoch with optimistic lock and isolate stale accumulators."""
        outcome = self._ledger.rollback_to_epoch(expected_epoch, target_epoch, reason=reason)
        isolated = self._bank.activate_epoch(outcome.active_epoch)
        self._active_state(outcome.active_epoch)
        payload = outcome.to_dict()
        payload["bank_isolated_epochs"] = isolated
        return payload

    def get_health(self) -> dict[str, Any]:
        s = self._ledger.summary()
        return {
            "status": "ok", "service": "tea-roast-accum", "active_epoch": s["active_epoch"],
            "recipe_name": s["recipe_name"], "commits": s["commit_count"], "watermark_ms": self._watermark_ms,
        }

    def get_ledger_view(self, limit: int = 20) -> dict[str, Any]:
        return {
            "summary": self._ledger.summary(),
            "active_epoch": self._ledger.get_active_epoch().to_dict(),
            "epochs": [e.to_dict() for e in self._ledger.list_epochs()],
            "commits": [c.to_dict() for c in self._ledger.list_commits(limit=limit)],
            "snapshots": [s.to_dict() for s in self._ledger.list_snapshots(limit=limit)],
        }

    def get_audit_view(self) -> dict[str, Any]:
        active = self._ledger.get_active_epoch()
        return {
            "active_epoch": active.rule_epoch, "recipe_name": active.recipe_name,
            "watermark_ms": self._watermark_ms, "future_quarantined_total": self._future_quarantined_total,
            "reconcile_chain_digest": self._chain_digest, "last_parity_max_delta": self._last_parity_delta,
            "merged_state": self._active_state(active.rule_epoch).to_dict(),
            "verdict": None if self._last_verdict is None else self._last_verdict.to_dict(),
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
            "checkpoint_digest": res["merged"]["numeric_digest"],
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
        }

    def run_benchmark(self, items_total: int = 400, batches: int = 10) -> dict[str, Any]:
        return run_streaming_benchmark(self._ledger.get_active_epoch(), items_total=items_total, batches=batches).to_dict()

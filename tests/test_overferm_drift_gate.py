from __future__ import annotations

import math
import unittest

from tea_roast_accum.drum_batch_merge import empty_merged_state, reduce_scaled_samples
from tea_roast_accum.leaf_trough_intake import LeafDrumSample, ingest_trough_batch
from tea_roast_accum.overferm_drift_gate import (
    DriftVerdictStatus,
    evaluate_overferm_gate,
    stabilized_drum_weights,
)
from tea_roast_accum.polyphenol_scaler import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roll_press_accum import accumulate_micro_states
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig


def _epoch(
    rule_epoch: int = 1,
    drift_threshold: float = 1.6,
    weight_temp: float = 1.0,
) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name="drift-test",
        variance_floor=1e-9,
        scale_clip=8.0,
        grad_clip_norm=2.5,
        decay_rate=0.95,
        drift_threshold=drift_threshold,
        weight_temp=weight_temp,
        created_at_ms=1000,
    )


def _run_gate(samples: list[LeafDrumSample], cfg: RuleEpochConfig, prev_digest: str = "genesis"):
    intake = ingest_trough_batch(samples, watermark_ms=99_999)
    profile = fit_polyphenol_profile(intake.active_records, cfg)
    scaled = scale_leaf_records(intake.active_records, profile)
    merged = reduce_scaled_samples(scaled, cfg)
    grad = accumulate_micro_states([merged], cfg, macro_step=0)
    return evaluate_overferm_gate(merged, grad, cfg, previous_chain_digest=prev_digest)


class TestOverfermDriftGate(unittest.TestCase):
    def test_extreme_positive_and_negative_scores_avoid_overflow_and_underflow(self) -> None:
        huge_pos = {"DRUM-01": 1000.0, "DRUM-02": 999.0, "DRUM-03": 998.0}
        w_pos = stabilized_drum_weights(huge_pos, temperature=1.0)
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in w_pos.values()))
        self.assertAlmostEqual(sum(w_pos.values()), 1.0, places=12)
        self.assertGreater(w_pos["DRUM-01"], w_pos["DRUM-02"])

        huge_neg = {"DRUM-01": -1000.0, "DRUM-02": -1001.0, "DRUM-03": -5000.0}
        w_neg = stabilized_drum_weights(huge_neg, temperature=1.0)
        self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in w_neg.values()))
        self.assertAlmostEqual(sum(w_neg.values()), 1.0, places=12)
        self.assertGreater(w_neg["DRUM-01"], w_neg["DRUM-02"])

    def test_empty_score_map_and_non_finite_score_handling(self) -> None:
        self.assertEqual(stabilized_drum_weights({}), {})
        with self.assertRaises(ValueError):
            stabilized_drum_weights({"DRUM-01": math.inf})

    def test_outlier_drum_quarantined_without_poisoning_healthy_weights(self) -> None:
        samples = []
        for idx in range(4):
            for drum in ("DRUM-01", "DRUM-02", "DRUM-03"):
                samples.append(
                    LeafDrumSample(
                        harvest_lot="LOT-A",
                        drum_id=drum,
                        ts_ms=1000 + idx * 10,
                        ox_index=1e7 + 0.1 * idx,
                        moisture_pct=61.0,
                        drum_temp_c=214.0,
                        press_kpa=40.0,
                        grad_ox=0.1,
                        grad_press=0.1,
                    )
                )
            samples.append(
                LeafDrumSample(
                    harvest_lot="LOT-A",
                    drum_id="DRUM-04",
                    ts_ms=1000 + idx * 10,
                    ox_index=1e7 + 9.0,
                    moisture_pct=35.0,
                    drum_temp_c=275.0,
                    press_kpa=78.0,
                    grad_ox=2.8,
                    grad_press=2.4,
                )
            )
        verdict = _run_gate(samples, _epoch(drift_threshold=1.5))
        self.assertEqual(verdict.status, DriftVerdictStatus.PARTIAL_QUARANTINE)
        self.assertEqual(verdict.quarantined_drums, ("DRUM-04",))
        self.assertEqual(verdict.healthy_drums, ("DRUM-01", "DRUM-02", "DRUM-03"))
        by_drum = {a.drum_id: a for a in verdict.assessments}
        self.assertEqual(by_drum["DRUM-04"].weight, 0.0)
        self.assertAlmostEqual(
            sum(by_drum[d].weight for d in verdict.healthy_drums), 1.0, places=12
        )

    def test_all_drums_overfermented_triggers_halt(self) -> None:
        samples = [
            LeafDrumSample(
                harvest_lot="LOT-A",
                drum_id="DRUM-01",
                ts_ms=1000 + i,
                ox_index=1e7 + i * 0.2,
                moisture_pct=50.0,
                drum_temp_c=240.0,
                press_kpa=60.0,
                grad_ox=4.0,
                grad_press=3.0,
            )
            for i in range(4)
        ]
        verdict = _run_gate(samples, _epoch(drift_threshold=0.5))
        self.assertEqual(verdict.status, DriftVerdictStatus.OVERFERM_HALT)
        self.assertEqual(verdict.healthy_drums, ())
        self.assertEqual(verdict.quarantined_drums, ("DRUM-01",))

    def test_nominal_batch_produces_nominal_status(self) -> None:
        samples = [
            LeafDrumSample(
                harvest_lot="LOT-A",
                drum_id=f"DRUM-0{(i % 2) + 1}",
                ts_ms=1000 + i,
                ox_index=1e7 + (i % 2) * 0.05,
                moisture_pct=60.0,
                drum_temp_c=215.0,
                press_kpa=40.0,
                grad_ox=0.05,
                grad_press=-0.05,
            )
            for i in range(6)
        ]
        verdict = _run_gate(samples, _epoch(drift_threshold=2.0))
        self.assertEqual(verdict.status, DriftVerdictStatus.NOMINAL)
        self.assertEqual(verdict.quarantined_drums, ())

    def test_empty_merged_state_returns_empty_verdict(self) -> None:
        cfg = _epoch(rule_epoch=1)
        empty = empty_merged_state(rule_epoch=1)
        grad = accumulate_micro_states([empty], cfg)
        verdict = evaluate_overferm_gate(empty, grad, cfg)
        self.assertEqual(verdict.status, DriftVerdictStatus.EMPTY)
        self.assertEqual(verdict.assessments, ())

    def test_epoch_mismatch_rejected_and_chain_digest_propagates(self) -> None:
        cfg1 = _epoch(rule_epoch=1)
        cfg2 = _epoch(rule_epoch=2)
        empty1 = empty_merged_state(rule_epoch=1)
        grad1 = accumulate_micro_states([empty1], cfg1)
        with self.assertRaises(ValueError):
            evaluate_overferm_gate(empty1, grad1, cfg2)

        v1 = evaluate_overferm_gate(empty1, grad1, cfg1, previous_chain_digest="genesis")
        v2 = evaluate_overferm_gate(empty1, grad1, cfg1, previous_chain_digest=v1.reconcile_chain_digest)
        self.assertNotEqual(v1.reconcile_chain_digest, v2.reconcile_chain_digest)


if __name__ == "__main__":
    unittest.main()

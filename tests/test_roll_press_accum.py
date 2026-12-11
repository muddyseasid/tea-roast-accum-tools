from __future__ import annotations

import math
import unittest

from tea_roast_accum.drum_batch_merge import (
    empty_merged_state,
    reduce_scaled_samples,
)
from tea_roast_accum.leaf_trough_intake import LeafDrumSample, ingest_trough_batch
from tea_roast_accum.polyphenol_scaler import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roll_press_accum import (
    RollPressAccumulatorBank,
    accumulate_micro_states,
    compute_grad_step_from_totals,
)
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig


def _epoch(
    rule_epoch: int = 1,
    grad_clip_norm: float = 2.5,
    decay_rate: float = 0.9,
) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name=f"recipe-ep-{rule_epoch}",
        variance_floor=1e-9,
        scale_clip=8.0,
        grad_clip_norm=grad_clip_norm,
        decay_rate=decay_rate,
        drift_threshold=1.85,
        weight_temp=1.0,
        created_at_ms=1000,
    )


def _scaled_samples(cfg: RuleEpochConfig, grad_ox: float = 0.6, grad_press: float = 0.8, count: int = 8):
    raw = [
        LeafDrumSample(
            harvest_lot="LOT-1",
            drum_id=f"DRUM-0{(i % 2) + 1}",
            ts_ms=5000 + i * 10,
            ox_index=1e7 + i * 0.25,
            moisture_pct=60.0 - i * 0.2,
            drum_temp_c=215.0 + i * 0.3,
            press_kpa=42.0 + i * 0.4,
            grad_ox=grad_ox,
            grad_press=grad_press,
        )
        for i in range(count)
    ]
    intake = ingest_trough_batch(raw, watermark_ms=99_999)
    prof = fit_polyphenol_profile(intake.active_records, cfg)
    return scale_leaf_records(intake.active_records, prof)


class TestRollPressAccum(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        cfg = _epoch(grad_clip_norm=5.0, decay_rate=0.92)
        scaled = _scaled_samples(cfg, grad_ox=0.75, grad_press=-0.45, count=12)

        full_state = reduce_scaled_samples(scaled, cfg)
        micro_states = [
            reduce_scaled_samples(scaled[i : i + 3], cfg)
            for i in range(0, len(scaled), 3)
        ]
        step_full = accumulate_micro_states([full_state], cfg, macro_step=2)
        step_micro = accumulate_micro_states(micro_states, cfg, macro_step=2)

        self.assertEqual(step_full.active_samples, step_micro.active_samples)
        self.assertEqual(step_full.decayed_grad_ox, step_micro.decayed_grad_ox)
        self.assertEqual(step_full.decayed_grad_press, step_micro.decayed_grad_press)
        self.assertEqual(step_full.clipped_norm, step_micro.clipped_norm)

    def test_l2_norm_clipping_bounds_large_gradients(self) -> None:
        cfg = _epoch(grad_clip_norm=1.0, decay_rate=1.0)
        scaled = _scaled_samples(cfg, grad_ox=3.0, grad_press=4.0, count=4)
        st = reduce_scaled_samples(scaled, cfg)
        step = accumulate_micro_states([st], cfg, macro_step=0)

        self.assertTrue(step.was_clipped)
        self.assertAlmostEqual(step.raw_norm, 5.0, places=8)
        self.assertAlmostEqual(step.clipped_norm, 1.0, places=8)
        self.assertAlmostEqual(step.clipped_grad_ox, 0.6, places=8)
        self.assertAlmostEqual(step.clipped_grad_press, 0.8, places=8)

    def test_decay_schedule_scales_by_macro_step(self) -> None:
        cfg = _epoch(grad_clip_norm=10.0, decay_rate=0.8)
        scaled = _scaled_samples(cfg, grad_ox=1.0, grad_press=0.0, count=4)
        st = reduce_scaled_samples(scaled, cfg)
        step0 = accumulate_micro_states([st], cfg, macro_step=0)
        step2 = accumulate_micro_states([st], cfg, macro_step=2)

        self.assertAlmostEqual(step0.decayed_grad_ox, 1.0, places=8)
        self.assertAlmostEqual(step2.decayed_grad_ox, 0.64, places=8)
        self.assertAlmostEqual(step2.decay_factor, 0.64, places=12)

    def test_epoch_switch_and_rollback_isolate_stale_accumulators(self) -> None:
        bank = RollPressAccumulatorBank(initial_epoch=1)
        cfg1 = _epoch(rule_epoch=1)
        st1 = reduce_scaled_samples(_scaled_samples(cfg1, grad_ox=0.5, grad_press=0.2, count=4), cfg1)
        bank.ingest_merged_state(st1, cfg1)

        isolated = bank.activate_epoch(2)
        self.assertEqual(isolated, [1])
        self.assertTrue(bank.get_slot(1).isolated)
        self.assertFalse(bank.get_slot(2).isolated)
        self.assertEqual(bank.get_slot(2).active_samples, 0)

        cfg2 = _epoch(rule_epoch=2)
        st2 = reduce_scaled_samples(_scaled_samples(cfg2, grad_ox=1.2, grad_press=-0.4, count=2), cfg2)
        bank.ingest_merged_state(st2, cfg2)
        self.assertEqual(bank.get_slot(2).active_samples, 2)
        self.assertEqual(bank.get_slot(1).active_samples, 4)

        # Roll back to epoch 1: epoch 2 is now isolated and does not leak into epoch 1.
        iso_after_rb = bank.activate_epoch(1)
        self.assertEqual(iso_after_rb, [2])
        self.assertTrue(bank.get_slot(2).isolated)
        self.assertEqual(bank.get_slot(1).active_samples, 4)

    def test_bank_rejects_mismatched_epoch_ingestion(self) -> None:
        bank = RollPressAccumulatorBank(initial_epoch=2)
        cfg1 = _epoch(rule_epoch=1)
        st1 = empty_merged_state(rule_epoch=1)
        with self.assertRaises(ValueError):
            bank.ingest_merged_state(st1, cfg1)

    def test_accumulate_micro_states_rejects_cross_epoch_state(self) -> None:
        cfg2 = _epoch(rule_epoch=2)
        st1 = empty_merged_state(rule_epoch=1)
        with self.assertRaises(ValueError):
            accumulate_micro_states([st1], cfg2)

    def test_zero_active_samples_returns_zero_step_and_reset_clears_slot(self) -> None:
        cfg = _epoch(rule_epoch=1)
        zero_step = compute_grad_step_from_totals(1, 3, 0, 0, 0, cfg)
        self.assertEqual(zero_step.clipped_norm, 0.0)
        self.assertFalse(zero_step.was_clipped)
        self.assertTrue(math.isfinite(zero_step.decay_factor))

        bank = RollPressAccumulatorBank(initial_epoch=1)
        st = reduce_scaled_samples(_scaled_samples(cfg, count=4), cfg)
        bank.ingest_merged_state(st, cfg)
        bank.reset_epoch(1)
        self.assertEqual(bank.get_slot(1).active_samples, 0)


if __name__ == "__main__":
    unittest.main()

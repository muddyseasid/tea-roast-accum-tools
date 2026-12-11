from __future__ import annotations

import random
import unittest

from tea_roast_accum.drum_batch_merge import (
    MICRO_SCALE,
    build_batch_delta,
    empty_merged_state,
    float_to_micro,
    merge_drum_states,
    reduce_scaled_samples,
    retract_batch_delta,
)
from tea_roast_accum.leaf_trough_intake import LeafDrumSample, ingest_trough_batch
from tea_roast_accum.polyphenol_scaler import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig


def _epoch(rule_epoch: int = 1) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name="green-v1",
        variance_floor=1e-9,
        scale_clip=8.0,
        grad_clip_norm=2.5,
        decay_rate=0.95,
        drift_threshold=1.85,
        weight_temp=1.0,
        created_at_ms=1000,
    )


def _build_scaled(count: int = 16, include_masked: bool = False) -> tuple:
    rng = random.Random(42)
    drums = ("DRUM-01", "DRUM-02", "DRUM-03")
    raw = []
    for i in range(count):
        raw.append(
            LeafDrumSample(
                harvest_lot=f"LOT-{i % 2}",
                drum_id=drums[i % 3],
                ts_ms=10_000 + i * 100,
                ox_index=1e8 + rng.uniform(-2.0, 2.0),
                moisture_pct=58.0 + rng.uniform(-3.0, 3.0),
                drum_temp_c=215.0 + rng.uniform(-4.0, 4.0),
                press_kpa=42.0 + rng.uniform(-5.0, 5.0),
                grad_ox=rng.uniform(-0.5, 0.8),
                grad_press=rng.uniform(-0.4, 0.6),
            )
        )
    if include_masked:
        raw.append(
            LeafDrumSample(
                harvest_lot="LOT-0",
                drum_id="DRUM-01",
                ts_ms=10_050,
                ox_index=1e8 + 500.0,
                moisture_pct=50.0,
                drum_temp_c=260.0,
                press_kpa=70.0,
                grad_ox=99.0,
                grad_press=-88.0,
                purge_cycle=True,
            )
        )
    cfg = _epoch()
    intake = ingest_trough_batch(raw, watermark_ms=99_999)
    recs = intake.active_records + intake.masked_records
    profile = fit_polyphenol_profile(recs, cfg)
    return scale_leaf_records(recs, profile), cfg


class TestDrumBatchMerge(unittest.TestCase):
    def test_exact_micro_unit_conversion_for_high_offset_values(self) -> None:
        val = 100_000_000.12345678
        micro = float_to_micro(val)
        self.assertEqual(micro, 10_000_000_012_345_678)
        self.assertAlmostEqual(micro / MICRO_SCALE, val, places=8)

    def test_single_micro_full_shuffled_sharded_exact_equivalence(self) -> None:
        scaled, cfg = _build_scaled(count=21)
        full = reduce_scaled_samples(scaled, cfg)

        single = merge_drum_states([reduce_scaled_samples([s], cfg) for s in scaled])
        micro = merge_drum_states(
            [reduce_scaled_samples(scaled[i : i + 4], cfg) for i in range(0, len(scaled), 4)]
        )
        shuffled_list = list(scaled)
        random.Random(9914).shuffle(shuffled_list)
        shuffled = reduce_scaled_samples(shuffled_list, cfg)

        by_drum: dict[str, list] = {}
        for s in scaled:
            by_drum.setdefault(s.drum_id, []).append(s)
        sharded = merge_drum_states([reduce_scaled_samples(v, cfg) for v in by_drum.values()])

        for candidate in (single, micro, shuffled, sharded):
            self.assertEqual(candidate.numeric_digest, full.numeric_digest)
            self.assertEqual(candidate.global_ox_mean(), full.global_ox_mean())
            self.assertEqual(candidate.global_grad_vector(), full.global_grad_vector())
            self.assertEqual(candidate.global_ferm_energy_mean(), full.global_ferm_energy_mean())

    def test_masked_samples_have_strictly_zero_numeric_contribution(self) -> None:
        scaled_with_mask, cfg = _build_scaled(count=15, include_masked=True)
        active_only = tuple(s for s in scaled_with_mask if s.active)
        st_masked = reduce_scaled_samples(scaled_with_mask, cfg)
        st_clean = reduce_scaled_samples(active_only, cfg)

        self.assertEqual(st_masked.total_active, st_clean.total_active)
        self.assertEqual(st_masked.total_masked, 1)
        self.assertEqual(st_masked.numeric_digest, st_clean.numeric_digest)
        self.assertEqual(st_masked.global_grad_vector(), st_clean.global_grad_vector())

    def test_late_batch_retraction_restores_exact_prior_state_idempotently(self) -> None:
        scaled, cfg = _build_scaled(count=18)
        part_a = scaled[:12]
        part_b = scaled[12:]

        state_a = reduce_scaled_samples(part_a, cfg)
        delta_b = build_batch_delta("batch-late-b", part_b, cfg)
        merged_ab = merge_drum_states([state_a, delta_b.state])
        self.assertNotEqual(merged_ab.numeric_digest, state_a.numeric_digest)

        retracted = retract_batch_delta(merged_ab, delta_b)
        retracted_again = retract_batch_delta(retracted, delta_b)
        self.assertEqual(retracted.numeric_digest, state_a.numeric_digest)
        self.assertEqual(retracted.global_ox_mean(), state_a.global_ox_mean())
        self.assertEqual(retracted_again.numeric_digest, state_a.numeric_digest)
        self.assertIn("batch-late-b", retracted_again.retracted_keys)

    def test_merge_rejects_cross_epoch_states(self) -> None:
        s1 = empty_merged_state(rule_epoch=1)
        s2 = empty_merged_state(rule_epoch=2)
        with self.assertRaises(ValueError):
            merge_drum_states([s1, s2])

    def test_retraction_rejects_epoch_mismatch(self) -> None:
        scaled, cfg1 = _build_scaled(count=6)
        st1 = reduce_scaled_samples(scaled, cfg1)
        cfg2 = _epoch(rule_epoch=2)
        delta2 = build_batch_delta("b2", scaled, cfg2)
        with self.assertRaises(ValueError):
            retract_batch_delta(st1, delta2)

    def test_empty_merged_state_returns_zero_metrics(self) -> None:
        empty = empty_merged_state(rule_epoch=1)
        self.assertEqual(empty.total_active, 0)
        self.assertEqual(empty.global_ox_mean(), 0.0)
        self.assertEqual(empty.global_grad_vector(), (0.0, 0.0))
        self.assertEqual(empty.global_ferm_energy_mean(), 0.0)


if __name__ == "__main__":
    unittest.main()

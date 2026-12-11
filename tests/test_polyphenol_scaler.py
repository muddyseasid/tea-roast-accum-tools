from __future__ import annotations

import math
import unittest

from tea_roast_accum.leaf_trough_intake import LeafDrumSample, ingest_trough_batch
from tea_roast_accum.polyphenol_scaler import (
    compute_channel_stats,
    fit_polyphenol_profile,
    merge_channel_stats,
    scale_leaf_records,
)
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig


def _epoch(
    rule_epoch: int = 1,
    variance_floor: float = 1e-9,
    scale_clip: float = 8.0,
) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name="test-green",
        variance_floor=variance_floor,
        scale_clip=scale_clip,
        grad_clip_norm=2.5,
        decay_rate=0.95,
        drift_threshold=1.85,
        weight_temp=1.0,
        created_at_ms=1000,
    )


def _sample(ts_ms: int, ox: float, moisture: float = 60.0, purge: bool = False) -> LeafDrumSample:
    return LeafDrumSample(
        harvest_lot="LOT-01",
        drum_id="DRUM-01",
        ts_ms=ts_ms,
        ox_index=ox,
        moisture_pct=moisture,
        drum_temp_c=215.0 + (ts_ms % 5),
        press_kpa=40.0 + (ts_ms % 3),
        grad_ox=0.1,
        grad_press=-0.1,
        purge_cycle=purge,
    )


class TestPolyphenolScaler(unittest.TestCase):
    def test_high_offset_polyphenol_avoids_catastrophic_cancellation(self) -> None:
        base = 1e9
        values = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        stats = compute_channel_stats("ox_index", values, variance_floor=1e-12)
        self.assertFalse(stats.degenerate)
        self.assertAlmostEqual(stats.mean - base, 2.5, places=10)
        self.assertAlmostEqual(stats.variance, 1.25, places=10)
        self.assertAlmostEqual(stats.std, math.sqrt(1.25), places=10)

    def test_empty_and_single_bucket_return_degenerate_safe_zero(self) -> None:
        empty = compute_channel_stats("ox_index", [])
        self.assertTrue(empty.degenerate)
        self.assertEqual(empty.count, 0)
        self.assertEqual(empty.std, 0.0)

        single = compute_channel_stats("ox_index", [1e8 + 4.2])
        self.assertTrue(single.degenerate)
        self.assertEqual(single.count, 1)
        self.assertEqual(single.std, 0.0)

    def test_zero_variance_constant_drum_guards_against_nan(self) -> None:
        samples = [_sample(1000 + i, ox=1e7 + 5.0, moisture=60.0) for i in range(5)]
        intake = ingest_trough_batch(samples, watermark_ms=2000)
        cfg = _epoch(variance_floor=1e-9)
        profile = fit_polyphenol_profile(intake.active_records, cfg)
        self.assertTrue(profile.ox_stats.degenerate)
        scaled = scale_leaf_records(intake.active_records, profile)
        self.assertTrue(all(item.scaled_ox == 0.0 for item in scaled))
        self.assertTrue(all(math.isfinite(item.ferm_energy) for item in scaled))

    def test_masked_records_excluded_from_profile_and_emit_zero_payload(self) -> None:
        clean = [_sample(1000 + i, ox=1e7 + i * 0.5, moisture=58.0 + i) for i in range(4)]
        with_masked = clean + [
            _sample(1050, ox=1e7 + 99999.0, moisture=12.0, purge=True),
        ]
        cfg = _epoch()
        in_clean = ingest_trough_batch(clean, watermark_ms=2000)
        in_dirty = ingest_trough_batch(with_masked, watermark_ms=2000)
        p_clean = fit_polyphenol_profile(in_clean.active_records, cfg)
        p_dirty = fit_polyphenol_profile(in_dirty.active_records + in_dirty.masked_records, cfg)

        self.assertAlmostEqual(p_clean.ox_stats.mean, p_dirty.ox_stats.mean, places=12)
        self.assertAlmostEqual(p_clean.ox_stats.variance, p_dirty.ox_stats.variance, places=12)
        scaled_dirty = scale_leaf_records(in_dirty.active_records + in_dirty.masked_records, p_dirty)
        masked_out = [s for s in scaled_dirty if not s.active]
        self.assertEqual(len(masked_out), 1)
        self.assertEqual(masked_out[0].ferm_energy, 0.0)
        self.assertEqual(masked_out[0].grad_ox, 0.0)

    def test_merge_channel_stats_matches_full_batch_moments(self) -> None:
        base = 1e8
        part1 = [base + 0.1, base + 0.4, base + 0.7]
        part2 = [base + 1.2, base + 1.8, base + 2.3, base + 2.9]
        s1 = compute_channel_stats("ox_index", part1)
        s2 = compute_channel_stats("ox_index", part2)
        merged = merge_channel_stats(s1, s2)
        full = compute_channel_stats("ox_index", part1 + part2)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.variance, full.variance, places=10)

    def test_scale_clip_and_rule_epoch_propagation(self) -> None:
        samples = [
            _sample(1000, ox=10.0),
            _sample(1001, ox=10.0),
            _sample(1002, ox=10.0),
            _sample(1003, ox=10.0),
            _sample(1004, ox=10.0),
            _sample(1005, ox=500.0),
        ]
        intake = ingest_trough_batch(samples, watermark_ms=2000)
        cfg = _epoch(rule_epoch=3, scale_clip=1.5)
        profile = fit_polyphenol_profile(intake.active_records, cfg)
        scaled = scale_leaf_records(intake.active_records, profile)
        self.assertEqual(profile.rule_epoch, 3)
        self.assertTrue(all(s.rule_epoch == 3 for s in scaled))
        self.assertLessEqual(max(abs(s.scaled_ox) for s in scaled), 1.5 + 1e-12)

    def test_order_independent_profile_on_permuted_records(self) -> None:
        samples = [_sample(1000 + i, ox=1e8 + i * 0.37, moisture=55.0 + i * 0.8) for i in range(6)]
        in_a = ingest_trough_batch(samples, watermark_ms=2000)
        in_b = ingest_trough_batch(list(reversed(samples)), watermark_ms=2000)
        cfg = _epoch()
        pa = fit_polyphenol_profile(in_a.active_records, cfg)
        pb = fit_polyphenol_profile(in_b.active_records, cfg)
        self.assertEqual(pa.ox_stats.mean, pb.ox_stats.mean)
        self.assertEqual(pa.ox_stats.variance, pb.ox_stats.variance)


if __name__ == "__main__":
    unittest.main()

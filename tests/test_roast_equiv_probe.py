from __future__ import annotations

import unittest

from tea_roast_accum.roast_equiv_probe import (
    generate_synthetic_tea_samples,
    run_streaming_benchmark,
    verify_five_regime_parity,
)
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig


def _default_epoch(rule_epoch: int = 1, drift_threshold: float = 1.85) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name="spring-green-v1",
        variance_floor=1e-9,
        scale_clip=8.0,
        grad_clip_norm=2.5,
        decay_rate=0.95,
        drift_threshold=drift_threshold,
        weight_temp=1.0,
        created_at_ms=1000,
    )


class TestRoastEquivProbe(unittest.TestCase):
    def test_synthetic_generator_includes_masked_future_and_outlier(self) -> None:
        samples, wm = generate_synthetic_tea_samples(
            count=24,
            seed=9914,
            include_masked=True,
            include_future=True,
            include_outlier_drum=True,
        )
        self.assertEqual(len(samples), 28)
        self.assertTrue(any(s.purge_cycle for s in samples))
        self.assertTrue(any(s.empty_trough for s in samples))
        self.assertTrue(any(s.ts_ms > wm for s in samples))

    def test_five_regime_parity_passes_within_strict_tolerance(self) -> None:
        cfg = _default_epoch()
        samples, wm = generate_synthetic_tea_samples(count=32, seed=101)
        report = verify_five_regime_parity(
            samples, cfg, watermark_ms=wm, micro_batch_size=5, tolerance=1e-12
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_all_equal)
        self.assertTrue(report.masked_zero_contribution_ok)
        self.assertTrue(report.retraction_exact_ok)
        self.assertLessEqual(report.max_abs_delta, 1e-12)
        self.assertEqual(
            set(report.regimes.keys()),
            {"full_batch", "single_record", "micro_batch", "shuffled", "sharded_by_drum"},
        )

    def test_five_regime_parity_holds_under_high_offset_1e9(self) -> None:
        cfg = _default_epoch()
        samples, wm = generate_synthetic_tea_samples(count=28, seed=202, high_offset=1e9)
        report = verify_five_regime_parity(
            samples, cfg, watermark_ms=wm, micro_batch_size=3, tolerance=1e-12
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_abs_delta, 1e-12)

    def test_five_regime_parity_holds_with_micro_batch_size_one(self) -> None:
        cfg = _default_epoch()
        samples, wm = generate_synthetic_tea_samples(count=20, seed=303)
        report = verify_five_regime_parity(
            samples, cfg, watermark_ms=wm, micro_batch_size=1, tolerance=1e-12
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_all_equal)

    def test_five_regime_parity_handles_empty_input_gracefully(self) -> None:
        cfg = _default_epoch()
        report = verify_five_regime_parity([], cfg, watermark_ms=1000)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_abs_delta, 0.0)

    def test_streaming_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        cfg = _default_epoch()
        small = run_streaming_benchmark(cfg, items_total=60, batches=4, seed=9914)
        large = run_streaming_benchmark(cfg, items_total=180, batches=9, seed=9914)
        self.assertEqual(small.items_total, 60)
        self.assertEqual(large.items_total, 180)
        self.assertGreater(small.items_per_sec, 0.0)
        self.assertGreater(large.p95_batch_ms, 0.0)
        # Peak memory per item must not blow up quadratically as items triple.
        self.assertLess(large.bytes_per_item, small.bytes_per_item * 2.5 + 2048.0)

    def test_report_serialization_contains_expected_keys(self) -> None:
        cfg = _default_epoch()
        samples, wm = generate_synthetic_tea_samples(count=16, seed=404)
        payload = verify_five_regime_parity(samples, cfg, watermark_ms=wm).to_dict()
        self.assertIn("passed", payload)
        self.assertIn("max_abs_delta", payload)
        self.assertIn("regimes", payload)
        self.assertEqual(len(payload["regimes"]), 5)


if __name__ == "__main__":
    unittest.main()

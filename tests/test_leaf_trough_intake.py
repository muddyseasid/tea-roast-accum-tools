from __future__ import annotations

import math
import unittest

from tea_roast_accum.leaf_trough_intake import (
    SENTINEL_VALUE,
    LeafDrumSample,
    MaskReason,
    advance_watermark,
    canonical_sort_samples,
    classify_sample_mask,
    ingest_trough_batch,
    partition_by_drum,
    slice_micro_batches,
)


def _make_sample(
    lot: str = "LOT-A",
    drum: str = "DRUM-01",
    ts_ms: int = 1000,
    ox: float = 1e7 + 1.25,
    moisture: float = 60.0,
    temp: float = 215.0,
    press: float = 40.0,
    grad_ox: float = 0.2,
    grad_press: float = -0.1,
    purge: bool = False,
    empty: bool = False,
) -> LeafDrumSample:
    return LeafDrumSample(
        harvest_lot=lot,
        drum_id=drum,
        ts_ms=ts_ms,
        ox_index=ox,
        moisture_pct=moisture,
        drum_temp_c=temp,
        press_kpa=press,
        grad_ox=grad_ox,
        grad_press=grad_press,
        purge_cycle=purge,
        empty_trough=empty,
    )


class TestLeafTroughIntake(unittest.TestCase):
    def test_causal_watermark_quarantines_future_samples(self) -> None:
        samples = [
            _make_sample(ts_ms=1000),
            _make_sample(ts_ms=2000),
            _make_sample(ts_ms=2001),
            _make_sample(ts_ms=5000),
        ]
        res = ingest_trough_batch(samples, watermark_ms=2000)
        self.assertEqual(len(res.active_records), 2)
        self.assertEqual(len(res.future_quarantined), 2)
        self.assertTrue(
            all(r.mask_reason is MaskReason.FUTURE_WATERMARK for r in res.future_quarantined)
        )
        self.assertTrue(all(r.sample.ts_ms <= 2000 for r in res.active_records))

    def test_mask_classification_for_purge_empty_sentinel_and_non_finite(self) -> None:
        cases = [
            (_make_sample(purge=True), MaskReason.PURGE_CYCLE),
            (_make_sample(empty=True), MaskReason.EMPTY_TROUGH),
            (_make_sample(ox=SENTINEL_VALUE), MaskReason.SENTINEL_READING),
            (_make_sample(temp=math.nan), MaskReason.NON_FINITE),
            (_make_sample(moisture=108.5), MaskReason.OUT_OF_RANGE_MOISTURE),
        ]
        for sample, expected_reason in cases:
            active, reason = classify_sample_mask(sample, watermark_ms=5000)
            self.assertFalse(active)
            self.assertEqual(reason, expected_reason)

    def test_canonical_ordering_independent_of_arrival_permutation(self) -> None:
        s1 = _make_sample(lot="LOT-B", drum="DRUM-02", ts_ms=3000)
        s2 = _make_sample(lot="LOT-A", drum="DRUM-03", ts_ms=1000)
        s3 = _make_sample(lot="LOT-A", drum="DRUM-01", ts_ms=2000)
        s4 = _make_sample(lot="LOT-A", drum="DRUM-01", ts_ms=1000)
        ordered_a = canonical_sort_samples([s1, s2, s3, s4])
        ordered_b = canonical_sort_samples([s3, s4, s1, s2])
        self.assertEqual(
            [s.canonical_key() for s in ordered_a],
            [s.canonical_key() for s in ordered_b],
        )
        self.assertEqual(
            [s.canonical_key() for s in ordered_a],
            [
                ("LOT-A", "DRUM-01", 1000),
                ("LOT-A", "DRUM-01", 2000),
                ("LOT-A", "DRUM-03", 1000),
                ("LOT-B", "DRUM-02", 3000),
            ],
        )

    def test_duplicate_canonical_keys_deduplicated_deterministically(self) -> None:
        dup_a = _make_sample(lot="LOT-A", drum="DRUM-01", ts_ms=1000, ox=100.1)
        dup_b = _make_sample(lot="LOT-A", drum="DRUM-01", ts_ms=1000, ox=100.9)
        res1 = ingest_trough_batch([dup_a, dup_b], watermark_ms=2000)
        res2 = ingest_trough_batch([dup_b, dup_a], watermark_ms=2000)
        self.assertEqual(res1.duplicate_keys_dropped, 1)
        self.assertEqual(res2.duplicate_keys_dropped, 1)
        self.assertEqual(res1.active_records[0].sample.ox_index, res2.active_records[0].sample.ox_index)

    def test_dict_payload_ingestion_and_drum_counts(self) -> None:
        raw = [
            _make_sample(drum="DRUM-02", ts_ms=1100).to_dict(),
            _make_sample(drum="DRUM-01", ts_ms=1200).to_dict(),
            _make_sample(drum="DRUM-01", ts_ms=1300, purge=True).to_dict(),
        ]
        res = ingest_trough_batch(raw, watermark_ms=2000)
        self.assertEqual(res.drum_counts, {"DRUM-01": 1, "DRUM-02": 1})
        self.assertEqual(len(res.masked_records), 1)

    def test_partition_by_drum_preserves_canonical_order(self) -> None:
        samples = [
            _make_sample(drum="DRUM-02", ts_ms=2000),
            _make_sample(drum="DRUM-01", ts_ms=3000),
            _make_sample(drum="DRUM-01", ts_ms=1000),
        ]
        res = ingest_trough_batch(samples, watermark_ms=5000)
        parts = partition_by_drum(res.active_records)
        self.assertEqual(list(parts.keys()), ["DRUM-01", "DRUM-02"])
        self.assertEqual([r.sample.ts_ms for r in parts["DRUM-01"]], [1000, 3000])

    def test_advance_watermark_monotonic_and_micro_batch_slicing(self) -> None:
        self.assertEqual(advance_watermark(5000, 3000), 5000)
        self.assertEqual(advance_watermark(5000, 7500), 7500)
        samples = [_make_sample(ts_ms=1000 + i) for i in range(7)]
        chunks = slice_micro_batches(samples, 3)
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])
        with self.assertRaises(ValueError):
            slice_micro_batches(samples, 0)


if __name__ == "__main__":
    unittest.main()

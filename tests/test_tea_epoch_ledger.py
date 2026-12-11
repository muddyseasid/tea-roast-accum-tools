from __future__ import annotations

import pathlib
import tempfile
import unittest

from tea_roast_accum.tea_epoch_ledger import (
    EpochConflictError,
    LedgerStateError,
    TeaEpochLedger,
)


class TestTeaEpochLedger(unittest.TestCase):
    def test_initial_epoch_bootstrapped_in_memory(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            active = ledger.get_active_epoch()
            self.assertEqual(active.rule_epoch, 1)
            self.assertTrue(active.is_active)
            self.assertEqual(active.recipe_name, "spring-green-v1")

    def test_register_epoch_with_optimistic_lock_rejects_stale_writer(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            ep2 = ledger.register_epoch(
                expected_epoch=1,
                recipe_name="summer-oolong-v2",
                drift_threshold=1.5,
                grad_clip_norm=2.0,
            )
            self.assertEqual(ep2.rule_epoch, 2)
            self.assertEqual(ledger.get_active_epoch().rule_epoch, 2)

            with self.assertRaises(EpochConflictError):
                ledger.register_epoch(
                    expected_epoch=1,
                    recipe_name="stale-conflict",
                )

    def test_rollback_switches_active_epoch_and_reports_isolated_epochs(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            ledger.register_epoch(expected_epoch=1, recipe_name="v2")
            ledger.register_epoch(expected_epoch=2, recipe_name="v3")
            outcome = ledger.rollback_to_epoch(
                expected_epoch=3,
                target_epoch=1,
                reason="overheat-recovery",
            )
            self.assertEqual(outcome.previous_epoch, 3)
            self.assertEqual(outcome.active_epoch, 1)
            self.assertEqual(outcome.isolated_epochs, (2, 3))
            self.assertEqual(ledger.get_active_epoch().rule_epoch, 1)

    def test_rollback_conflict_and_missing_target_errors(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            with self.assertRaises(EpochConflictError):
                ledger.rollback_to_epoch(expected_epoch=99, target_epoch=1)
            with self.assertRaises(LedgerStateError):
                ledger.rollback_to_epoch(expected_epoch=1, target_epoch=77)

    def test_idempotent_batch_commit_deduplication(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            rec1, replayed1 = ledger.record_commit(
                batch_key="shift-a-01",
                rule_epoch=1,
                payload_digest="p-hash",
                merged_digest="m-hash",
                active_count=12,
                masked_count=2,
                future_count=1,
            )
            rec2, replayed2 = ledger.record_commit(
                batch_key="shift-a-01",
                rule_epoch=1,
                payload_digest="p-hash-other",
                merged_digest="m-hash-other",
                active_count=99,
                masked_count=0,
                future_count=0,
            )
            self.assertFalse(replayed1)
            self.assertTrue(replayed2)
            self.assertEqual(rec1.merged_digest, rec2.merged_digest)
            self.assertEqual(rec2.active_count, 12)

    def test_mark_retracted_is_idempotent(self) -> None:
        with TeaEpochLedger(":memory:") as ledger:
            ledger.record_commit("b-retract", 1, "p", "m", 4, 0, 0)
            self.assertTrue(ledger.mark_retracted("b-retract"))
            self.assertFalse(ledger.mark_retracted("b-retract"))
            self.assertFalse(ledger.mark_retracted("missing-key"))
            found = ledger.find_commit("b-retract")
            self.assertIsNotNone(found)
            assert found is not None
            self.assertTrue(found.retracted)

    def test_wal_file_persistence_for_commits_and_ferm_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(pathlib.Path(tmp) / "tea_ledger.db")
            with TeaEpochLedger(db_file) as ledger:
                ledger.record_commit("file-b01", 1, "pd", "md", 10, 1, 0)
                snap = ledger.record_snapshot(
                    rule_epoch=1,
                    batch_key="file-b01",
                    active_count=10,
                    ox_mean=1e8 + 0.5,
                    grad_norm=0.42,
                    drift_status="nominal",
                    quarantined_drums=["DRUM-04"],
                    watermark_ms=1710000005000,
                )
                self.assertGreater(snap.snapshot_id, 0)

            with TeaEpochLedger(db_file) as reopened:
                summary = reopened.summary()
                self.assertEqual(summary["commit_count"], 1)
                self.assertEqual(summary["snapshot_count"], 1)
                snaps = reopened.list_snapshots(limit=5)
                self.assertEqual(snaps[0].quarantined_drums, ("DRUM-04",))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for dental_ledger SQLite WAL persistence, optimistic locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from zirconia_crown.dental_ledger import (
    BatchCommitRecord,
    DentalLedgerService,
    LedgerError,
    OptimisticLockError,
    QuarantinedShardRecord,
    RetractedPuckRecord,
    VersionNotFoundError,
)


class TestDentalLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = DentalLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_wal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "zirconia_wal.db")
            file_ledger = DentalLedgerService(db_path=db_file)
            try:
                self.assertEqual(file_ledger.journal_mode, "wal")
                self.assertEqual(file_ledger.get_active_version().version, 1)
            finally:
                file_ledger.close()

    def test_idempotent_batch_commit_and_conflict_detection(self) -> None:
        rec = BatchCommitRecord(
            sinter_batch_id="WAL-BATCH-01",
            recipe_version=1,
            valid_count=12,
            mean_tp=16.51,
            var_tp=0.02,
            digest_sha256="a" * 64,
            committed_ts=1760000100,
        )
        saved, created = self.ledger.commit_batch_idempotent(rec)
        replay, created_again = self.ledger.commit_batch_idempotent(rec)
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertEqual(saved, replay)

        conflicting = BatchCommitRecord(
            sinter_batch_id="WAL-BATCH-01",
            recipe_version=1,
            valid_count=12,
            mean_tp=16.90,
            var_tp=0.05,
            digest_sha256="b" * 64,
            committed_ts=1760000105,
        )
        with self.assertRaises(LedgerError):
            self.ledger.commit_batch_idempotent(conflicting)

    def test_optimistic_lock_prevents_stale_checkpoint_overwrite(self) -> None:
        cp0 = self.ledger.get_checkpoint(1)
        self.assertEqual(cp0.revision, 0)
        cp1 = self.ledger.advance_checkpoint(
            recipe_version=1,
            expected_rev=0,
            step_index=1,
            densify_weight=0.995,
            power_bias=-0.01,
            decay_factor=0.02,
        )
        self.assertEqual(cp1.revision, 1)
        with self.assertRaises(OptimisticLockError):
            self.ledger.advance_checkpoint(
                recipe_version=1,
                expected_rev=0,
                step_index=2,
                densify_weight=0.990,
                power_bias=-0.02,
                decay_factor=0.019,
            )

    def test_recipe_version_register_and_rollback_transitions(self) -> None:
        v2 = self.ledger.register_version(2, "5Y-PSZ-HighTP", 18.2, 0.75, activate=True)
        self.assertEqual(v2.status, "active")
        self.assertEqual(self.ledger.get_active_version().version, 2)
        restored = self.ledger.rollback_to_version(1)
        self.assertEqual(restored.version, 1)
        self.assertEqual(restored.status, "active")
        statuses = {v.version: v.status for v in self.ledger.list_versions()}
        self.assertEqual(statuses[1], "active")
        self.assertEqual(statuses[2], "rolled_back")

    def test_quarantine_and_retraction_persistence_and_snapshot(self) -> None:
        self.ledger.record_quarantine(
            QuarantinedShardRecord(
                sinter_batch_id="WAL-Q-01",
                shard_id=2,
                recipe_version=1,
                reason="micro_crack_detected",
                deviation_tp=2.4,
                recorded_ts=1760000200,
            )
        )
        inserted = self.ledger.record_retraction(
            RetractedPuckRecord(
                puck_code="ZR-01-00009",
                sinter_batch_id="WAL-Q-01",
                recipe_version=1,
                old_tp=16.8,
                reason="late_recheck",
                recorded_ts=1760000210,
            )
        )
        self.assertTrue(inserted)
        snap = self.ledger.export_snapshot()
        self.assertEqual(len(snap.quarantined_shards), 1)
        self.assertEqual(len(snap.retracted_pucks), 1)
        self.assertEqual(snap.quarantined_shards[0].shard_id, 2)

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        with self.assertRaises(VersionNotFoundError):
            self.ledger.rollback_to_version(99)


if __name__ == "__main__":
    unittest.main()

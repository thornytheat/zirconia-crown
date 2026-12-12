"""Unit tests for crown_compare five-mode parity, fault replay, and O(N) benchmarks."""

from __future__ import annotations

import unittest

from zirconia_crown.crown_compare import CrownCompareService
from zirconia_crown.dental_ledger import DentalLedgerService


class TestCrownCompare(unittest.TestCase):
    def setUp(self) -> None:
        self.compare = CrownCompareService()
        self.ledger = DentalLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_five_mode_parity_strict_equivalence(self) -> None:
        active = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(active.version)
        cohort = self.compare.generate_synthetic_cohort(
            count=24, sinter_batch_id="PARITY-24", recipe_version=active.version
        )
        report = self.compare.run_five_mode_parity(cohort, active, cp, micro_batch_size=4, shard_count=3)
        self.assertTrue(report.all_aligned)
        self.assertEqual(len(report.modes), 5)
        self.assertLessEqual(report.max_mean_diff, 1e-12)
        self.assertLessEqual(report.max_var_diff, 1e-12)
        self.assertLessEqual(report.max_weight_diff, 1e-12)

    def test_five_mode_parity_with_prime_length_and_poison_padding(self) -> None:
        active = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(active.version)
        cohort = self.compare.generate_synthetic_cohort(
            count=19, sinter_batch_id="PARITY-PRIME-19", recipe_version=active.version, seed=313
        )
        report = self.compare.run_five_mode_parity(cohort, active, cp, micro_batch_size=5, shard_count=3)
        self.assertTrue(report.all_aligned)
        digests = {m.digest_sha256 for m in report.modes}
        self.assertEqual(len(digests), 1)

    def test_fault_replay_verifies_parity_quarantine_and_rollback(self) -> None:
        replay = self.compare.run_fault_replay(db_path=":memory:")
        self.assertTrue(replay.five_mode_parity.all_aligned)
        self.assertTrue(replay.quarantine_triggered)
        self.assertIn(2, replay.quarantined_shards)
        self.assertTrue(replay.stale_version_rejected)
        self.assertEqual(replay.active_version_after_rollback, 1)

    def test_benchmark_linear_scaling_and_bounded_memory(self) -> None:
        small = self.compare.run_benchmark(items=200, batch_size=16, shard_count=4)
        large = self.compare.run_benchmark(items=800, batch_size=16, shard_count=4)
        self.assertGreater(small.throughput_items_per_sec, 0.0)
        self.assertGreater(large.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(large.peak_memory_kb, 0.0)
        # 4x items should stay well within linear memory growth (not O(N^2) blowup)
        self.assertLess(large.peak_memory_kb, max(small.peak_memory_kb * 8.0, 2048.0))

    def test_pipeline_batch_end_to_end_commit(self) -> None:
        cohort = self.compare.generate_synthetic_cohort(count=16, sinter_batch_id="PIPE-E2E-01")
        reduction, verdict = self.compare.run_pipeline_batch(cohort, self.ledger, batch_size=5, shard_count=3)
        self.assertEqual(reduction.valid_count, 16)
        self.assertTrue(verdict.accepted)
        self.assertEqual(self.ledger.export_snapshot().committed_batches, 1)

    def test_synthetic_cohort_reproducibility(self) -> None:
        a = self.compare.generate_synthetic_cohort(count=10, seed=9001)
        b = self.compare.generate_synthetic_cohort(count=10, seed=9001)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

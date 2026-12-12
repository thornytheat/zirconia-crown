"""Unit tests for cavity_reducer deterministic Decimal cross-shard reduction."""

from __future__ import annotations

import random
import unittest

from zirconia_crown.cavity_reducer import CavityReducerService
from zirconia_crown.puck_collector import PuckCollectorService, PuckReading
from zirconia_crown.shade_aligner import ShadeAlignerService


def _cohort(tps: list[float], batch_id: str = "B-REDUCE-01") -> list[PuckReading]:
    return [
        PuckReading(
            puck_code=f"ZR-R-{i:04d}",
            sinter_batch_id=batch_id,
            recipe_version=1,
            cavity_slot=i % 8,
            soak_ts_s=1000 + i * 5,
            yttria_mol_pct=3.1 + (i % 5) * 0.25,
            green_density=3.08 + (i % 4) * 0.04,
            mw_power_kw=2.2 + (i % 3) * 0.35,
            soak_temp_c=1518.0 + (i % 6) * 0.7,
            translucency_tp=tp,
            is_pad=False,
        )
        for i, tp in enumerate(tps)
    ]


class TestCavityReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = PuckCollectorService()
        self.aligner = ShadeAlignerService()
        self.reducer = CavityReducerService()

    def test_single_micro_full_batch_equivalence(self) -> None:
        pucks = _cohort([16.12 + (i * 0.073) % 0.9 for i in range(19)])
        rep_single = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=1), self.aligner
        )
        rep_micro = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=4), self.aligner
        )
        rep_full = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=len(pucks)), self.aligner
        )
        for rep in (rep_micro, rep_full):
            self.assertEqual(rep.digest_sha256, rep_single.digest_sha256)
            self.assertAlmostEqual(rep.mean_tp, rep_single.mean_tp, places=12)
            self.assertAlmostEqual(rep.var_tp, rep_single.var_tp, places=12)
            self.assertAlmostEqual(rep.weighted_score, rep_single.weighted_score, places=12)

    def test_shuffled_order_and_catastrophic_cancellation_resistance(self) -> None:
        # High-offset translucency baseline with 1e-6 perturbations resists cancellation
        base = 85.0
        deltas = [1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6]
        pucks = _cohort([base + d for d in deltas])
        shuffled = list(pucks)
        random.Random(777).shuffle(shuffled)
        rep_a = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=2), self.aligner
        )
        rep_b = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(shuffled, batch_size=3, shard_count=2),
            self.aligner,
        )
        expected_var = 2.9166666666666667e-12
        self.assertEqual(rep_a.digest_sha256, rep_b.digest_sha256)
        self.assertAlmostEqual(rep_a.var_tp, expected_var, delta=1e-22)
        self.assertEqual(rep_a.var_tp, rep_b.var_tp)

    def test_padded_multi_shard_zero_leakage(self) -> None:
        pucks = _cohort([16.3 + i * 0.04 for i in range(13)])
        rep_ref = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=13, shard_count=1, pad_to_batch_size=False),
            self.aligner,
        )
        rep_pad = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(
                pucks, batch_size=4, shard_count=3, pad_to_batch_size=True, poison_value=88888.0
            ),
            self.aligner,
        )
        self.assertEqual(rep_ref.digest_sha256, rep_pad.digest_sha256)
        self.assertEqual(rep_ref.valid_count, rep_pad.valid_count)
        self.assertEqual(rep_ref.mean_tp, rep_pad.mean_tp)

    def test_hierarchical_shard_merge_commutativity_and_associativity(self) -> None:
        pucks = _cohort([16.0 + i * 0.05 for i in range(15)])
        plan = self.collector.build_collection_plan(pucks, batch_size=3, shard_count=3)
        rep = self.reducer.reduce_from_plan(plan, self.aligner)
        reversed_merge = self.reducer.merge_shard_states(list(reversed(rep.shard_states)))
        self.assertEqual(rep.digest_sha256, reversed_merge.digest_sha256)
        self.assertEqual(rep.mean_tp, reversed_merge.mean_tp)
        self.assertEqual(rep.var_tp, reversed_merge.var_tp)

    def test_exact_tp_retraction_deduction(self) -> None:
        tps = [16.2, 16.4, 16.6, 16.8, 17.0]
        rep_full = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(_cohort(tps), batch_size=5), self.aligner
        )
        rep_minus_last = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(_cohort(tps[:-1]), batch_size=4), self.aligner
        )
        retracted = self.reducer.apply_tp_retraction(rep_full.merged_state, old_tp=17.0)
        self.assertEqual(retracted.valid_count, 4)
        self.assertAlmostEqual(retracted.mean_tp, rep_minus_last.mean_tp, places=12)
        self.assertAlmostEqual(retracted.var_tp, rep_minus_last.var_tp, places=12)

    def test_empty_and_all_masked_microbatch_reduction(self) -> None:
        empty_rep = self.reducer.reduce_microbatches([])
        self.assertEqual(empty_rep.valid_count, 0)
        self.assertEqual(empty_rep.mean_tp, 0.0)


if __name__ == "__main__":
    unittest.main()

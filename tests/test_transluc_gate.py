"""Unit tests for transluc_gate drift gating, crack quarantine, retraction, and rollback guard."""

from __future__ import annotations

import unittest

from zirconia_crown.cavity_reducer import CavityReducerService
from zirconia_crown.dental_ledger import DentalLedgerService
from zirconia_crown.puck_collector import PuckCollectorService, PuckReading
from zirconia_crown.shade_aligner import ShadeAlignerService
from zirconia_crown.transluc_gate import TranslucGateService, TranslucencyGatePolicy


def _make_pucks(
    batch_id: str,
    tps: list[float],
    recipe_ver: int = 1,
) -> list[PuckReading]:
    return [
        PuckReading(
            puck_code=f"ZR-GATE-{batch_id}-{i:03d}",
            sinter_batch_id=batch_id,
            recipe_version=recipe_ver,
            cavity_slot=i % 6,
            soak_ts_s=3000 + i * 10,
            yttria_mol_pct=3.5,
            green_density=3.15,
            mw_power_kw=2.5,
            soak_temp_c=1520.0,
            translucency_tp=tp,
            is_pad=False,
        )
        for i, tp in enumerate(tps)
    ]


class TestTranslucGate(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = PuckCollectorService()
        self.aligner = ShadeAlignerService()
        self.reducer = CavityReducerService()
        self.gate = TranslucGateService()
        self.ledger = DentalLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_clean_batch_accepted_and_committed_idempotently(self) -> None:
        pucks = _make_pucks("GATE-OK-01", [16.4, 16.5, 16.6, 16.5, 16.45, 16.55])
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=3, shard_count=2), self.aligner
        )
        v1 = self.gate.evaluate_and_commit(rep, self.ledger)
        v2 = self.gate.evaluate_and_commit(rep, self.ledger)
        self.assertTrue(v1.accepted)
        self.assertEqual(v1.status, "accepted")
        self.assertFalse(v1.idempotent_replay)
        self.assertTrue(v2.accepted)
        self.assertTrue(v2.idempotent_replay)
        self.assertEqual(self.ledger.get_checkpoint(1).revision, 1)

    def test_micro_cracked_shard_quarantined_and_excluded(self) -> None:
        base_pucks = _make_pucks("GATE-CRACK-01", [16.5] * 18)
        plan = self.collector.build_collection_plan(base_pucks, batch_size=6, shard_count=3)
        mutated: list[PuckReading] = []
        for mb in plan.microbatches:
            for p in mb.pucks:
                tp = 11.8 if mb.shard_id == 1 else 16.52
                mutated.append(
                    PuckReading(
                        puck_code=p.puck_code,
                        sinter_batch_id=p.sinter_batch_id,
                        recipe_version=p.recipe_version,
                        cavity_slot=p.cavity_slot,
                        soak_ts_s=p.soak_ts_s,
                        yttria_mol_pct=p.yttria_mol_pct,
                        green_density=p.green_density,
                        mw_power_kw=p.mw_power_kw,
                        soak_temp_c=p.soak_temp_c,
                        translucency_tp=tp,
                        is_pad=False,
                    )
                )
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(mutated, batch_size=6, shard_count=3),
            self.aligner,
        )
        verdict = self.gate.evaluate_and_commit(rep, self.ledger)
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.quarantined_shard_ids, (1,))
        self.assertAlmostEqual(verdict.clean_mean_tp, 16.52, places=6)
        self.assertEqual(len(self.ledger.list_quarantines(recipe_version=1)), 1)

    def test_batch_drift_exceeded_rejected(self) -> None:
        pucks = _make_pucks("GATE-DRIFT-01", [17.7, 17.8, 17.75, 17.85])
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=4, shard_count=1), self.aligner
        )
        verdict = self.gate.evaluate_and_commit(
            rep,
            self.ledger,
            policy=TranslucencyGatePolicy(max_shard_deviation_tp=3.0, max_batch_drift_tp=0.85),
        )
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.status, "rejected_drift_exceeded")
        self.assertEqual(self.ledger.get_checkpoint(1).revision, 0)

    def test_rolled_back_version_dirty_batch_isolated(self) -> None:
        self.ledger.register_version(2, "5Y-PSZ-v2", 18.0, 0.85, activate=True)
        self.ledger.rollback_to_version(1)
        dirty_v2 = _make_pucks("GATE-STALE-V2", [18.0, 18.1, 17.95, 18.05], recipe_ver=2)
        rep_v2 = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(dirty_v2, batch_size=2, shard_count=2),
            self.aligner,
        )
        verdict = self.gate.evaluate_and_commit(rep_v2, self.ledger)
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.status, "rejected_stale_version")
        self.assertEqual(self.ledger.get_checkpoint(1).revision, 0)
        self.assertIsNone(self.ledger.get_batch_commit("GATE-STALE-V2"))

    def test_late_spectrophotometer_retraction_exact_and_idempotent(self) -> None:
        pucks = _make_pucks("GATE-RET-01", [16.2, 16.4, 16.6, 16.8])
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=4), self.aligner
        )
        out1 = self.gate.retract_late_puck(
            puck_code=pucks[-1].puck_code,
            old_tp=16.8,
            current_state=rep.merged_state,
            reason="spectrophotometer_recheck_bubble",
            ledger=self.ledger,
        )
        out2 = self.gate.retract_late_puck(
            puck_code=pucks[-1].puck_code,
            old_tp=16.8,
            current_state=rep.merged_state,
            reason="duplicate_recheck",
            ledger=self.ledger,
        )
        self.assertTrue(out1.applied)
        self.assertEqual(out1.remaining_valid_count, 3)
        self.assertAlmostEqual(out1.adjusted_mean_tp, 16.4, places=12)
        self.assertFalse(out2.applied)
        self.assertEqual(out2.reason, "already_retracted")

    def test_all_shards_quarantined_returns_empty_rejection(self) -> None:
        pucks = _make_pucks("GATE-ALLBAD-01", [10.0, 10.1, 10.2, 10.3])
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=2, shard_count=2), self.aligner
        )
        verdict = self.gate.evaluate_and_commit(rep, self.ledger)
        self.assertFalse(verdict.accepted)
        self.assertEqual(verdict.status, "rejected_empty_after_quarantine")
        self.assertEqual(verdict.clean_valid_count, 0)


if __name__ == "__main__":
    unittest.main()

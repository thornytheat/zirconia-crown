"""Unit tests for microwave_step microbatch accumulation, clipping, and aging decay."""

from __future__ import annotations

import unittest

from zirconia_crown.cavity_reducer import CavityReducerService
from zirconia_crown.dental_ledger import DentalLedgerService, StaleVersionError
from zirconia_crown.microwave_step import MicrowaveStepService, StepScheduleConfig
from zirconia_crown.puck_collector import PuckCollectorService, PuckReading
from zirconia_crown.shade_aligner import ShadeAlignerService


def _sample_pucks(n: int = 10, base_tp: float = 16.9, recipe_ver: int = 1) -> list[PuckReading]:
    return [
        PuckReading(
            puck_code=f"ZR-STEP-{i:03d}",
            sinter_batch_id="B-STEP-01",
            recipe_version=recipe_ver,
            cavity_slot=i % 6,
            soak_ts_s=2000 + i * 10,
            yttria_mol_pct=3.2 + (i % 3) * 0.4,
            green_density=3.10 + (i % 4) * 0.03,
            mw_power_kw=2.3 + (i % 5) * 0.25,
            soak_temp_c=1519.0 + (i % 4) * 0.8,
            translucency_tp=base_tp + (i - n / 2) * 0.06,
            is_pad=False,
        )
        for i in range(n)
    ]


class TestMicrowaveStep(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = PuckCollectorService()
        self.aligner = ShadeAlignerService()
        self.reducer = CavityReducerService()
        self.stepper = MicrowaveStepService()
        self.ledger = DentalLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_microbatch_vs_full_batch_gradient_accumulation_invariance(self) -> None:
        pucks = _sample_pucks(n=10)
        recipe = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(recipe.version)
        rep_full = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=10, shard_count=1), self.aligner
        )
        rep_micro = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(
                pucks, batch_size=4, shard_count=3, pad_to_batch_size=True
            ),
            self.aligner,
        )
        upd_full = self.stepper.preview_step_update(rep_full, recipe, cp)
        upd_micro = self.stepper.preview_step_update(rep_micro, recipe, cp)
        self.assertAlmostEqual(upd_full.new_densify_weight, upd_micro.new_densify_weight, places=12)
        self.assertAlmostEqual(upd_full.new_power_bias, upd_micro.new_power_bias, places=12)
        self.assertAlmostEqual(upd_full.raw_grad_norm, upd_micro.raw_grad_norm, places=12)

    def test_clip_after_full_step_accumulation_invariance(self) -> None:
        pucks = _sample_pucks(n=9, base_tp=32.0)  # Large residual forces gradient clip
        cfg = StepScheduleConfig(base_lr=0.05, max_grad_norm=0.25)
        recipe = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(recipe.version)
        rep_single = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=1, shard_count=3), self.aligner
        )
        rep_full = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=9, shard_count=1), self.aligner
        )
        u1 = self.stepper.preview_step_update(rep_single, recipe, cp, config=cfg)
        u2 = self.stepper.preview_step_update(rep_full, recipe, cp, config=cfg)
        self.assertTrue(u1.was_clipped)
        self.assertTrue(u2.was_clipped)
        self.assertAlmostEqual(u1.clipped_grad_norm, 0.25, places=12)
        self.assertAlmostEqual(u1.new_densify_weight, u2.new_densify_weight, places=12)
        self.assertAlmostEqual(u1.new_power_bias, u2.new_power_bias, places=12)

    def test_magnetron_aging_decay_advances_once_per_logical_step(self) -> None:
        cfg = StepScheduleConfig(base_lr=0.04, aging_gamma=0.9, min_decay_lr=0.005)
        pucks = _sample_pucks(n=8)
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=2, shard_count=2), self.aligner
        )
        res1 = self.stepper.apply_step_and_commit(rep, self.ledger, config=cfg)
        res2 = self.stepper.apply_step_and_commit(rep, self.ledger, config=cfg)
        self.assertAlmostEqual(res1.effective_lr, 0.04, places=12)
        self.assertAlmostEqual(res2.effective_lr, 0.036, places=12)
        self.assertEqual(res2.step_index, 2)

    def test_apply_step_advances_wal_checkpoint_revision(self) -> None:
        pucks = _sample_pucks(n=6)
        rep = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks, batch_size=3), self.aligner
        )
        res = self.stepper.apply_step_and_commit(rep, self.ledger)
        self.assertIsNotNone(res.checkpoint)
        assert res.checkpoint is not None
        self.assertEqual(res.checkpoint.revision, 1)
        self.assertEqual(res.checkpoint.step_index, 1)

    def test_apply_step_rejects_stale_recipe_version(self) -> None:
        self.ledger.register_version(2, "v2", 18.0, 0.8, activate=True)
        self.ledger.rollback_to_version(1)
        pucks_v2 = _sample_pucks(n=6, recipe_ver=2)
        rep_v2 = self.reducer.reduce_from_plan(
            self.collector.build_collection_plan(pucks_v2, batch_size=3), self.aligner
        )
        with self.assertRaises(StaleVersionError):
            self.stepper.apply_step_and_commit(rep_v2, self.ledger)

    def test_zero_valid_puck_step_is_noop(self) -> None:
        rep_empty = self.reducer.reduce_microbatches([])
        recipe = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(recipe.version)
        upd = self.stepper.preview_step_update(rep_empty, recipe, cp)
        self.assertEqual(upd.valid_count, 0)
        self.assertEqual(upd.raw_grad_norm, 0.0)
        self.assertEqual(upd.new_densify_weight, cp.densify_weight)
        self.assertEqual(upd.new_power_bias, cp.power_bias)


if __name__ == "__main__":
    unittest.main()

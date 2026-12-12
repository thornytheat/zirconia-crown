"""Unit tests for shade_aligner feature scaling, sentinel isolation, and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from zirconia_crown.puck_collector import PuckCollectorService, PuckReading
from zirconia_crown.shade_aligner import ShadeAlignerService


def _puck(
    code: str,
    yttria: float = 3.5,
    density: float = 3.15,
    power: float = 2.5,
    temp: float = 1520.0,
    tp: float = 16.5,
    is_pad: bool = False,
) -> PuckReading:
    return PuckReading(
        puck_code=code,
        sinter_batch_id="B-ALIGN-01",
        recipe_version=1,
        cavity_slot=1,
        soak_ts_s=1000,
        yttria_mol_pct=yttria,
        green_density=density,
        mw_power_kw=power,
        soak_temp_c=temp,
        translucency_tp=tp,
        is_pad=is_pad,
    )


class TestShadeAligner(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = PuckCollectorService()
        self.aligner = ShadeAlignerService()

    def test_padding_slots_emit_exact_zero_contribution(self) -> None:
        pucks = [_puck("P1", yttria=3.0, tp=16.2), _puck("P2", yttria=4.0, tp=16.8)]
        plan_plain = self.collector.build_collection_plan(pucks, batch_size=2, pad_to_batch_size=False)
        plan_padded = self.collector.build_collection_plan(
            pucks, batch_size=4, pad_to_batch_size=True, poison_value=99999.0
        )
        prof_plain, _ = self.aligner.align_plan(plan_plain)
        prof_padded, aligned_padded = self.aligner.align_plan(plan_padded)
        self.assertEqual(prof_plain, prof_padded)
        pad_feats = [f for f in aligned_padded[0].features if f.valid_mask == 0]
        self.assertEqual(len(pad_feats), 2)
        for feat in pad_feats:
            self.assertEqual(feat.yttria_z, 0.0)
            self.assertEqual(feat.density_z, 0.0)
            self.assertEqual(feat.power_log_ratio, 0.0)
            self.assertEqual(feat.temp_delta_norm, 0.0)
            self.assertEqual(feat.translucency_tp, 0.0)
            self.assertEqual(feat.feature_weight, 0.0)

    def test_thermocouple_sentinel_isolation(self) -> None:
        pucks = [
            _puck("P-OK-1", temp=1520.0, tp=16.4),
            _puck("P-OK-2", temp=1522.0, tp=16.6),
            _puck("P-FAULT-LOW", temp=-999.0, tp=16.5),
            _puck("P-FAULT-NAN", temp=float("nan"), tp=16.5),
            _puck("P-FAULT-INF", power=float("inf"), tp=16.5),
        ]
        plan = self.collector.build_collection_plan(pucks, batch_size=5)
        profile, aligned = self.aligner.align_plan(plan)
        self.assertEqual(profile.valid_sample_count, 2)
        self.assertEqual(aligned[0].active_count, 2)
        self.assertEqual(aligned[0].isolated_sentinel_count, 3)
        isolated = [f for f in aligned[0].features if f.is_sentinel_isolated]
        self.assertEqual(len(isolated), 3)
        self.assertTrue(all(f.valid_mask == 0 and f.translucency_tp == 0.0 for f in isolated))

    def test_zero_variance_cohort_safe_zscore(self) -> None:
        pucks = [_puck(f"P-CONST-{i}", yttria=3.5, density=3.15, tp=16.5) for i in range(6)]
        plan = self.collector.build_collection_plan(pucks, batch_size=3)
        profile, aligned = self.aligner.align_plan(plan)
        self.assertEqual(profile.yttria_std, 0.0)
        self.assertEqual(profile.density_std, 0.0)
        for mb in aligned:
            for feat in mb.features:
                self.assertEqual(feat.yttria_z, 0.0)
                self.assertEqual(feat.density_z, 0.0)
                self.assertTrue(math.isfinite(feat.power_log_ratio))

    def test_extreme_microwave_power_clamped_without_overflow(self) -> None:
        pucks = [
            _puck("P-NORMAL", power=2.5, temp=1520.0),
            _puck("P-SPIKE", power=1e12, temp=2400.0),
            _puck("P-TINY", power=1e-9, temp=100.0),
        ]
        plan = self.collector.build_collection_plan(pucks, batch_size=3)
        _, aligned = self.aligner.align_plan(plan)
        for feat in aligned[0].features:
            self.assertTrue(math.isfinite(feat.power_log_ratio))
            self.assertTrue(math.isfinite(feat.temp_delta_norm))
            self.assertLessEqual(abs(feat.temp_delta_norm), 10.0)

    def test_profile_order_invariance(self) -> None:
        pucks = [_puck(f"P-{i:02d}", yttria=3.0 + i * 0.13, density=3.05 + i * 0.02) for i in range(9)]
        plan_a = self.collector.build_collection_plan(pucks, batch_size=3)
        plan_b = self.collector.build_collection_plan(list(reversed(pucks)), batch_size=5)
        self.assertEqual(self.aligner.fit_profile(plan_a), self.aligner.fit_profile(plan_b))

    def test_all_sentinel_or_padded_cohort_fallback(self) -> None:
        pucks = [_puck("P-BAD", temp=-999.0), _puck("P-PAD", is_pad=True)]
        plan = self.collector.build_collection_plan(pucks, batch_size=2)
        profile, aligned = self.aligner.align_plan(plan)
        self.assertEqual(profile.valid_sample_count, 0)
        self.assertEqual(aligned[0].active_count, 0)


if __name__ == "__main__":
    unittest.main()

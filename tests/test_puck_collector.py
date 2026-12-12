"""Unit tests for puck_collector tray chunking, padding masks, and soak windows."""

from __future__ import annotations

import random
import unittest

from zirconia_crown.puck_collector import (
    PuckCollectorService,
    PuckReading,
    SoakWindow,
)


def _make_puck(code: str, ts_s: int = 1000, tp: float = 16.5, is_pad: bool = False) -> PuckReading:
    return PuckReading(
        puck_code=code,
        sinter_batch_id="B-COLLECT-01",
        recipe_version=1,
        cavity_slot=0,
        soak_ts_s=ts_s,
        yttria_mol_pct=3.5,
        green_density=3.15,
        mw_power_kw=2.5,
        soak_temp_c=1520.0,
        translucency_tp=tp,
        is_pad=is_pad,
    )


class TestPuckCollector(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PuckCollectorService()

    def test_half_open_window_boundary_cutoff(self) -> None:
        windows = (
            SoakWindow("W1", 1000, 1100),
            SoakWindow("W2", 1100, 1200),
        )
        pucks = [
            _make_puck("P-999", ts_s=999),
            _make_puck("P-1000", ts_s=1000),
            _make_puck("P-1099", ts_s=1099),
            _make_puck("P-1100", ts_s=1100),
            _make_puck("P-1199", ts_s=1199),
            _make_puck("P-1200", ts_s=1200),
        ]
        grouped = self.svc.partition_by_windows(pucks, windows)
        self.assertEqual([p.puck_code for p in grouped["W1"]], ["P-1000", "P-1099"])
        self.assertEqual([p.puck_code for p in grouped["W2"]], ["P-1100", "P-1199"])

    def test_deterministic_cavity_shard_order_independence(self) -> None:
        pucks = [_make_puck(f"ZR-SHARD-{i:03d}") for i in range(25)]
        shuffled = list(pucks)
        random.Random(99).shuffle(shuffled)
        shards_a = self.svc.shard_readings(pucks, shard_count=4)
        shards_b = self.svc.shard_readings(shuffled, shard_count=4)
        for sid in range(4):
            self.assertEqual(
                {p.puck_code for p in shards_a[sid]},
                {p.puck_code for p in shards_b[sid]},
            )

    def test_tray_padding_and_valid_mask_alignment(self) -> None:
        pucks = [_make_puck(f"ZR-PAD-{i:02d}") for i in range(7)]
        plan = self.svc.build_collection_plan(
            readings=pucks,
            batch_size=4,
            shard_count=1,
            pad_to_batch_size=True,
            poison_value=9999.0,
        )
        self.assertEqual(plan.total_valid, 7)
        self.assertEqual(plan.total_padded, 1)
        self.assertEqual(len(plan.microbatches), 2)
        tail = plan.microbatches[-1]
        self.assertEqual(tail.valid_mask, (1, 1, 1, 0))
        self.assertTrue(tail.pucks[-1].is_pad)
        self.assertEqual(tail.pucks[-1].translucency_tp, 9999.0)

    def test_empty_readings_plan(self) -> None:
        plan = self.svc.build_collection_plan([], batch_size=4, shard_count=2)
        self.assertEqual(plan.total_valid, 0)
        self.assertEqual(plan.total_padded, 0)
        self.assertEqual(plan.microbatches, ())

    def test_invalid_window_bounds_rejected(self) -> None:
        bad_win = (SoakWindow("BAD", 1200, 1200),)
        with self.assertRaises(ValueError):
            self.svc.partition_by_windows([_make_puck("P-1", ts_s=1200)], bad_win)

    def test_window_filter_drops_out_of_range_pucks(self) -> None:
        win = SoakWindow("SOAK-A", 1000, 1050)
        pucks = [
            _make_puck("P-IN-1", ts_s=1000),
            _make_puck("P-IN-2", ts_s=1049),
            _make_puck("P-EDGE", ts_s=1050),
            _make_puck("P-EARLY", ts_s=999),
        ]
        plan = self.svc.build_collection_plan(pucks, batch_size=4, shard_count=1, window=win)
        self.assertEqual(plan.total_valid, 2)
        self.assertEqual(plan.dropped_out_of_window, 2)


if __name__ == "__main__":
    unittest.main()

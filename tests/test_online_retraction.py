"""Tests for online bad-puck retraction, release board, and streaming recompute."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from zirconia_crown.cavity_reducer.puck_fold import finalize_reduction
from zirconia_crown.cavity_reducer import CavityReducerService
from zirconia_crown.crown_compare import CrownCompareService
from zirconia_crown.dental_ledger import (
    ASSESSMENT_INVALIDATED,
    ASSESSMENT_RECOMPUTED,
    DentalLedgerService,
    OptimisticLockError,
    PuckNotFoundError,
)
from zirconia_crown.puck_collector import PuckCollectorService, PuckReading
from zirconia_crown.puck_collector.tray_chunker import assign_cavity_shard
from zirconia_crown.shade_aligner import ShadeAlignerService
from zirconia_crown.transluc_gate import TranslucGateService


def _make_pucks(batch_id: str, tps: list[float], recipe_ver: int = 1) -> list[PuckReading]:
    return [
        PuckReading(
            puck_code=f"ZR-ONL-{batch_id}-{i:03d}",
            sinter_batch_id=batch_id,
            recipe_version=recipe_ver,
            cavity_slot=i % 6,
            soak_ts_s=4000 + i * 10,
            yttria_mol_pct=3.5 + (i % 3) * 0.05,
            green_density=3.15,
            mw_power_kw=2.5,
            soak_temp_c=1520.0,
            translucency_tp=tp,
            is_pad=False,
        )
        for i, tp in enumerate(tps)
    ]


class TestOnlineRetraction(unittest.TestCase):
    def setUp(self) -> None:
        self.collector = PuckCollectorService()
        self.aligner = ShadeAlignerService()
        self.reducer = CavityReducerService()
        self.gate = TranslucGateService(reducer=self.reducer)
        self.compare = CrownCompareService()
        self.ledger = DentalLedgerService(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def _commit(self, batch_id: str, tps: list[float], recipe_ver: int = 1):
        pucks = _make_pucks(batch_id, tps, recipe_ver=recipe_ver)
        plan = self.collector.build_collection_plan(pucks, batch_size=4, shard_count=3)
        _, aligned = self.aligner.align_plan(plan)
        reduction = self.reducer.reduce_microbatches(aligned)
        verdict = self.gate.evaluate_and_commit(
            reduction,
            ledger=self.ledger,
            clean_features=[f for mb in aligned for f in mb.features if f.valid_mask == 1],
        )
        return pucks, reduction, verdict

    def test_retraction_matches_from_scratch_survivor_recompute(self) -> None:
        tps = [16.2, 16.35, 16.5, 16.65, 16.8, 16.45, 16.55, 16.4, 16.6, 16.5]
        pucks, reduction, verdict = self._commit("ONL-EXACT-01", tps)
        self.assertTrue(verdict.accepted)
        victim = pucks[4]
        outcome = self.gate.retract_committed_puck(
            puck_code=victim.puck_code,
            sinter_batch_id="ONL-EXACT-01",
            reason="spectrophotometer_recheck_rejected",
            ledger=self.ledger,
            expected_tp=16.8,
        )
        self.assertTrue(outcome.applied)
        survivors = [p for p in pucks if p.puck_code != victim.puck_code]
        # The online recompute intentionally keeps the commit-time scaling
        # profile; the reference recompute must reuse it rather than refit.
        full_plan = self.collector.build_collection_plan(pucks, batch_size=4, shard_count=3)
        profile = self.aligner.fit_profile(full_plan)
        survivor_plan = self.collector.build_collection_plan(survivors, batch_size=4, shard_count=3)
        _, aligned = self.aligner.align_plan(survivor_plan, profile=profile)
        fresh = self.reducer.reduce_microbatches(aligned)
        self.assertEqual(outcome.remaining_valid_count, fresh.valid_count)
        self.assertAlmostEqual(outcome.adjusted_mean_tp, fresh.mean_tp, places=12)
        self.assertAlmostEqual(outcome.adjusted_var_tp, fresh.var_tp, places=12)
        self.assertAlmostEqual(outcome.adjusted_weighted_score, fresh.weighted_score, places=12)
        self.assertEqual(outcome.adjusted_digest_sha256, fresh.digest_sha256)

        review = self.compare.reconcile_committed_batch("ONL-EXACT-01", self.ledger)
        self.assertTrue(review.consistent)
        self.assertTrue(review.digest_match)
        self.assertEqual(review.retracted_count, 1)
        self.assertEqual(review.assessment_status, ASSESSMENT_INVALIDATED)

    def test_retry_is_idempotent_and_deducts_once(self) -> None:
        pucks, _, verdict = self._commit("ONL-IDEM-01", [16.1, 16.2, 16.3, 16.4, 16.5, 16.6])
        victim = pucks[2]
        first = self.gate.retract_committed_puck(
            victim.puck_code, "ONL-IDEM-01", "recheck_scrap", self.ledger
        )
        second = self.gate.retract_committed_puck(
            victim.puck_code, "ONL-IDEM-01", "retry_recheck_scrap", self.ledger
        )
        third = self.gate.retract_committed_puck(
            victim.puck_code, "ONL-IDEM-01", "retry_again", self.ledger
        )
        self.assertTrue(first.applied)
        self.assertFalse(second.applied)
        self.assertEqual(second.reason, "already_retracted")
        self.assertEqual(second.remaining_valid_count, first.remaining_valid_count)
        self.assertEqual(third.remaining_valid_count, 5)
        retractions = self.ledger.list_retractions(sinter_batch_id="ONL-IDEM-01")
        self.assertEqual(len(retractions), 1)
        commit = self.ledger.get_batch_commit("ONL-IDEM-01")
        self.assertEqual(commit.valid_count, 5)

    def test_release_board_holds_tainted_lineage_only(self) -> None:
        self._commit("ONL-REL-A", [16.4, 16.5, 16.6, 16.5, 16.45, 16.55])
        self._commit("ONL-REL-B", [16.42, 16.52, 16.58, 16.48, 16.46, 16.54])
        self._commit("ONL-REL-C", [16.44, 16.51, 16.57, 16.49, 16.47, 16.53])
        board_before = self.ledger.release_board(recipe_version=1)
        self.assertTrue(all(e.releasable for e in board_before))

        self.gate.retract_committed_puck(
            "ZR-ONL-ONL-REL-B-001", "ONL-REL-B", "recheck_bad", self.ledger
        )
        board = {e.sinter_batch_id: e for e in self.ledger.release_board(recipe_version=1)}
        self.assertTrue(board["ONL-REL-A"].releasable)
        self.assertFalse(board["ONL-REL-B"].releasable)
        self.assertFalse(board["ONL-REL-C"].releasable)
        # holds counts invalidated batches at or before each row: B and C both.
        self.assertEqual(board["ONL-REL-C"].holds, 2)

        # New reporting during taint must still succeed and must not be falsely released.
        _, _, new_verdict = self._commit("ONL-REL-D", [16.5, 16.5, 16.5, 16.5])
        self.assertTrue(new_verdict.accepted)
        board = {e.sinter_batch_id: e for e in self.ledger.release_board(recipe_version=1)}
        self.assertFalse(board["ONL-REL-D"].releasable)

    def test_recompute_reconciles_ledger_checkpoint_and_review_sheet(self) -> None:
        pucks_a, _, _ = self._commit(
            "ONL-REC-A", [16.2, 16.35, 16.5, 16.65, 16.8, 16.45, 16.55, 16.4]
        )
        pucks_b, _, _ = self._commit(
            "ONL-REC-B", [16.3, 16.4, 16.5, 16.6, 16.7, 16.5, 16.55, 16.45]
        )
        victim = pucks_a[4]
        self.gate.retract_committed_puck(
            victim.puck_code, "ONL-REC-A", "recheck_scrap", self.ledger
        )

        # Reference: replay survivors of A plus full B from scratch on an
        # independent ledger, yielding the exact expected checkpoint trajectory.
        survivors_a = [p for p in pucks_a if p.puck_code != victim.puck_code]
        ref_ledger = DentalLedgerService(":memory:")
        try:
            ref_recipe = ref_ledger.get_active_version()
            ref_gate = TranslucGateService()
            for cohort in (survivors_a, pucks_b):
                plan = self.collector.build_collection_plan(cohort, batch_size=4, shard_count=3)
                _, aligned = self.aligner.align_plan(plan)
                reduction = self.reducer.reduce_microbatches(aligned)
                ref_gate.evaluate_and_commit(
                    reduction,
                    ledger=ref_ledger,
                    clean_features=[f for mb in aligned for f in mb.features if f.valid_mask == 1],
                )
            ref_cp = ref_ledger.get_checkpoint(1)

            report = self.gate.recompute_version(1, self.ledger)
            self.assertEqual(len(report.blocked_batches), 0)
            final_cp = self.ledger.get_checkpoint(1)
            self.assertAlmostEqual(final_cp.densify_weight, ref_cp.densify_weight, places=12)
            self.assertAlmostEqual(final_cp.power_bias, ref_cp.power_bias, places=12)
            self.assertEqual(final_cp.step_index, ref_cp.step_index)
        finally:
            ref_ledger.close()

        for batch_id in ("ONL-REC-A", "ONL-REC-B"):
            review = self.compare.reconcile_committed_batch(batch_id, self.ledger)
            self.assertTrue(review.consistent, batch_id)
            self.assertEqual(review.assessment_status, ASSESSMENT_RECOMPUTED)
        board = self.ledger.release_board(recipe_version=1)
        self.assertTrue(all(e.releasable for e in board))

    def test_rollback_does_not_touch_other_version_results(self) -> None:
        self.ledger.register_version(2, "5Y-PSZ-v2", 18.0, 0.9, activate=True)
        self.ledger.rollback_to_version(1)
        pucks_v1, _, v1_verdict = self._commit("ONL-ISO-V1", [16.4, 16.5, 16.6, 16.5])
        self.assertTrue(v1_verdict.accepted)
        cp_v1_before = self.ledger.get_checkpoint(1)
        cp_v2_before = self.ledger.get_checkpoint(2)

        outcome = self.gate.retract_committed_puck(
            pucks_v1[1].puck_code, "ONL-ISO-V1", "scrap_after_rollback", self.ledger
        )
        self.assertTrue(outcome.applied)
        self.assertEqual(outcome.recipe_version, 1)
        # v2 checkpoint and commit namespace remain untouched.
        cp_v2_after = self.ledger.get_checkpoint(2)
        self.assertEqual(cp_v2_after, cp_v2_before)
        self.assertEqual(self.ledger.count_invalidated(2), 0)
        self.assertEqual(self.ledger.get_checkpoint(1).revision, cp_v1_before.revision)

        self.gate.recompute_version(1, self.ledger)
        self.assertEqual(self.ledger.get_checkpoint(2), cp_v2_before)
        v1_cp = self.ledger.get_checkpoint(1)
        self.assertEqual(v1_cp.step_index, 1)

    def test_unknown_puck_and_batch_return_not_found_contract(self) -> None:
        self._commit("ONL-404-01", [16.4, 16.5, 16.6, 16.5])
        with self.assertRaises(PuckNotFoundError):
            self.gate.retract_committed_puck(
                "ZR-GHOST-999", "ONL-404-01", "recheck", self.ledger
            )
        with self.assertRaises(PuckNotFoundError):
            self.gate.retract_committed_puck(
                "ZR-ONL-ONL-404-01-000", "ONL-MISSING", "recheck", self.ledger
            )

    def test_expected_tp_mismatch_rejects_without_mutation(self) -> None:
        pucks, _, _ = self._commit("ONL-TP-01", [16.4, 16.5, 16.6, 16.5])
        with self.assertRaises(PuckNotFoundError):
            self.gate.retract_committed_puck(
                pucks[0].puck_code,
                "ONL-TP-01",
                "recheck",
                self.ledger,
                expected_tp=9.99,
            )
        self.assertEqual(
            self.ledger.get_batch_commit("ONL-TP-01").valid_count, 4
        )
        self.assertEqual(self.ledger.list_retractions("ONL-TP-01"), [])

    def test_empty_after_retraction_blocked_not_released(self) -> None:
        pucks, _, _ = self._commit("ONL-EMPTY-01", [16.4, 16.5])
        for puck in list(pucks):
            try:
                self.gate.retract_committed_puck(
                    puck.puck_code, "ONL-EMPTY-01", "recheck_scrap", self.ledger
                )
            except PuckNotFoundError:
                pass
        report = self.gate.recompute_version(1, self.ledger)
        self.assertEqual(report.blocked_batches, ("ONL-EMPTY-01",))
        board = {e.sinter_batch_id: e for e in self.ledger.release_board(1)}
        self.assertFalse(board["ONL-EMPTY-01"].releasable)

    def test_concurrent_retraction_attempts_deduct_once(self) -> None:
        pucks, _, _ = self._commit(
            "ONL-CONC-01", [16.1, 16.2, 16.3, 16.4, 16.5, 16.6, 16.7, 16.8]
        )
        victim = pucks[3].puck_code
        outcomes: list[object] = []
        errors: list[Exception] = []

        def worker() -> None:
            try:
                outcomes.append(
                    self.gate.retract_committed_puck(
                        victim, "ONL-CONC-01", "concurrent_recheck", self.ledger
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        applied = [o for o in outcomes if getattr(o, "applied", False)]
        self.assertEqual(len(applied), 1)
        self.assertEqual(self.ledger.get_batch_commit("ONL-CONC-01").valid_count, 7)
        self.assertEqual(len(self.ledger.list_retractions("ONL-CONC-01")), 1)

    def test_multiple_retractions_accumulate_exactly(self) -> None:
        tps = [16.1, 16.25, 16.4, 16.55, 16.7, 16.45, 16.6, 16.35, 16.5, 16.65]
        pucks, _, _ = self._commit("ONL-MULTI-01", tps)
        victims = [pucks[1], pucks[4], pucks[7]]
        for victim in victims:
            outcome = self.gate.retract_committed_puck(
                victim.puck_code, "ONL-MULTI-01", "recheck_scrap", self.ledger
            )
            self.assertTrue(outcome.applied)
        survivors = [p for p in pucks if p not in victims]
        full_plan = self.collector.build_collection_plan(pucks, batch_size=4, shard_count=3)
        profile = self.aligner.fit_profile(full_plan)
        survivor_plan = self.collector.build_collection_plan(survivors, batch_size=4, shard_count=3)
        _, aligned = self.aligner.align_plan(survivor_plan, profile=profile)
        fresh = self.reducer.reduce_microbatches(aligned)
        review = self.compare.reconcile_committed_batch("ONL-MULTI-01", self.ledger)
        self.assertEqual(review.ledger_valid_count, 7)
        self.assertTrue(review.consistent)
        self.assertEqual(review.recomputed_digest, fresh.digest_sha256)
        self.assertEqual(len(self.ledger.list_retractions("ONL-MULTI-01")), 3)

    def test_idempotent_retry_after_recompute_does_not_retain(self) -> None:
        pucks, _, _ = self._commit("ONL-STABLE-01", [16.4, 16.5, 16.6, 16.5, 16.55])
        victim = pucks[2].puck_code
        self.gate.retract_committed_puck(victim, "ONL-STABLE-01", "scrap", self.ledger)
        self.gate.recompute_version(1, self.ledger)
        self.assertEqual(
            self.ledger.get_batch_assessment("ONL-STABLE-01"), ASSESSMENT_RECOMPUTED
        )
        retry = self.gate.retract_committed_puck(
            victim, "ONL-STABLE-01", "post_recompute_retry", self.ledger
        )
        self.assertFalse(retry.applied)
        self.assertEqual(retry.reason, "already_retracted")
        # A duplicate retry must not move a recomputed batch back to invalidated.
        self.assertEqual(
            self.ledger.get_batch_assessment("ONL-STABLE-01"), ASSESSMENT_RECOMPUTED
        )
        board = self.ledger.release_board(1)
        self.assertTrue(all(e.releasable for e in board))

    def test_retraction_works_alongside_quarantined_shard(self) -> None:
        # Build a batch where one shard is micro-crack quarantined, then
        # retract a clean puck from a surviving (non-quarantined) shard.
        base = _make_pucks(
            "ONL-Q-RET-01", [16.5] * 18
        )
        plan = self.collector.build_collection_plan(base, batch_size=6, shard_count=3)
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
        pucks, reduction, verdict = self._commit_raw(
            "ONL-Q-RET-01", mutated, batch_size=6, shard_count=3
        )
        self.assertTrue(verdict.accepted)
        self.assertEqual(verdict.quarantined_shard_ids, (1,))

        # Persisted bundle must be a self-consistent clean cohort already.
        bundle = self.ledger.get_batch_puck_bundle("ONL-Q-RET-01")
        review_before = self.compare.reconcile_committed_batch("ONL-Q-RET-01", self.ledger)
        self.assertTrue(review_before.consistent)
        clean_codes = {e.puck_code for e in bundle.entries}

        victim = next(p for p in pucks if p.puck_code in clean_codes)
        outcome = self.gate.retract_committed_puck(
            victim.puck_code, "ONL-Q-RET-01", "recheck_scrap", self.ledger
        )
        self.assertTrue(outcome.applied)
        review_after = self.compare.reconcile_committed_batch("ONL-Q-RET-01", self.ledger)
        self.assertTrue(review_after.consistent)
        self.assertTrue(review_after.digest_match)
        self.assertEqual(review_after.ledger_valid_count, review_before.ledger_valid_count - 1)

        report = self.gate.recompute_version(1, self.ledger)
        self.assertEqual(report.blocked_batches, ())
        self.assertTrue(
            self.compare.reconcile_committed_batch("ONL-Q-RET-01", self.ledger).consistent
        )

    def _commit_raw(self, batch_id, pucks, batch_size, shard_count):
        plan = self.collector.build_collection_plan(
            pucks, batch_size=batch_size, shard_count=shard_count
        )
        _, aligned = self.aligner.align_plan(plan)
        reduction = self.reducer.reduce_microbatches(aligned)
        verdict = self.gate.evaluate_and_commit(
            reduction,
            ledger=self.ledger,
            clean_features=[f for mb in aligned for f in mb.features if f.valid_mask == 1],
        )
        return pucks, reduction, verdict

    def test_cross_shard_retraction_preserves_per_shard_accumulators(self) -> None:
        tps = [16.2 + 0.05 * (i % 7) for i in range(15)]
        pucks, _, verdict = self._commit("ONL-SHARD-01", tps)
        self.assertTrue(verdict.accepted)
        # Choose victims on distinct cavity shards.
        by_shard: dict[int, PuckReading] = {}
        for puck in pucks:
            sid = assign_cavity_shard(puck.puck_code, shard_count=3)
            by_shard.setdefault(sid, puck)
        self.assertGreaterEqual(len(by_shard), 2)
        chosen = list(by_shard.values())[:2]
        for victim in chosen:
            self.gate.retract_committed_puck(
                victim.puck_code, "ONL-SHARD-01", "recheck_scrap", self.ledger
            )
        bundle = self.ledger.get_batch_puck_bundle("ONL-SHARD-01")
        review = self.compare.reconcile_committed_batch("ONL-SHARD-01", self.ledger)
        self.assertTrue(review.consistent)
        # Persisted per-shard states rebuild to the same digest as the entries.
        shard_states = [self.reducer.load_state(raw) for raw in json.loads(bundle.shard_states_json)]
        merged = self.reducer.load_state(bundle.merged_state_json)
        self.assertEqual(
            finalize_reduction(merged, shard_states).digest_sha256,
            review.recomputed_digest,
        )

    def test_recompute_inactive_rolled_back_version(self) -> None:
        # Commit v1 while v1 is active, then make v1 fully historical.
        pucks_v1, _, verdict = self._commit("ONL-INACT-01", [16.4, 16.5, 16.6, 16.5, 16.55])
        self.assertTrue(verdict.accepted)
        self.ledger.register_version(2, "5Y-PSZ-v2", 18.0, 0.9, activate=True)
        self.ledger.rollback_to_version(1)
        self.ledger.register_version(3, "7Y-v3", 19.0, 1.0, activate=True)
        self.assertEqual(self.ledger.get_active_version().version, 3)
        self.gate.retract_committed_puck(
            pucks_v1[2].puck_code, "ONL-INACT-01", "scrap", self.ledger
        )
        report = self.gate.recompute_version(1, self.ledger)
        self.assertEqual(report.recomputed_batches, 1)
        review = self.compare.reconcile_committed_batch("ONL-INACT-01", self.ledger)
        self.assertTrue(review.consistent)
        # The actually active v3 checkpoint is untouched by v1 recomputation.
        v3_cp = self.ledger.get_checkpoint(3)
        self.assertEqual(v3_cp.step_index, 0)
        self.assertEqual(v3_cp.revision, 0)

    def test_recompute_restarts_whole_pass_on_concurrent_checkpoint_advance(self) -> None:
        pucks_a, _, _ = self._commit("ONL-RACE-A", [16.4, 16.5, 16.6, 16.5])
        pucks_b, _, _ = self._commit("ONL-RACE-B", [16.45, 16.55, 16.5, 16.48])
        self.gate.retract_committed_puck(
            pucks_a[1].puck_code, "ONL-RACE-A", "scrap", self.ledger
        )

        class FlakyLedger(DentalLedgerService):
            def __init__(self, inner: DentalLedgerService) -> None:
                self._inner = inner
                self.advance_calls = 0
                self._lock = inner._lock

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def advance_checkpoint(self, *args, **kwargs):
                self.advance_calls += 1
                if self.advance_calls == 1:
                    # Simulate a concurrent new-batch commit winning the revision.
                    self._inner.advance_checkpoint(
                        recipe_version=kwargs["recipe_version"],
                        expected_rev=kwargs["expected_rev"],
                        step_index=99,
                        densify_weight=0.5,
                        power_bias=0.25,
                        decay_factor=0.01,
                    )
                    raise OptimisticLockError("simulated concurrent commit")
                return self._inner.advance_checkpoint(*args, **kwargs)

        flaky = FlakyLedger(self.ledger)
        report = self.gate.recompute_version(1, flaky)
        self.assertGreaterEqual(report.passes, 2)
        self.assertEqual(report.pending_batches, ())
        # Final trajectory must equal an exact independent from-scratch replay.
        ref_ledger = DentalLedgerService(":memory:")
        try:
            ref_gate = TranslucGateService()
            survivors = [p for p in pucks_a if p.puck_code != pucks_a[1].puck_code]
            for cohort in (survivors, pucks_b):
                plan = self.collector.build_collection_plan(cohort, batch_size=4, shard_count=3)
                _, aligned = self.aligner.align_plan(plan)
                reduction = self.reducer.reduce_microbatches(aligned)
                ref_gate.evaluate_and_commit(
                    reduction,
                    ledger=ref_ledger,
                    clean_features=[f for mb in aligned for f in mb.features if f.valid_mask == 1],
                )
            ref_cp = ref_ledger.get_checkpoint(1)
            final_cp = self.ledger.get_checkpoint(1)
            self.assertAlmostEqual(final_cp.densify_weight, ref_cp.densify_weight, places=12)
            self.assertAlmostEqual(final_cp.power_bias, ref_cp.power_bias, places=12)
            self.assertEqual(final_cp.step_index, ref_cp.step_index)
        finally:
            ref_ledger.close()
        for batch_id in ("ONL-RACE-A", "ONL-RACE-B"):
            self.assertTrue(
                self.compare.reconcile_committed_batch(batch_id, self.ledger).consistent
            )


class TestLedgerMigration(unittest.TestCase):
    def test_legacy_file_db_migrates_and_keeps_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "legacy_zirconia.db")
            conn = sqlite3.connect(db_file)
            conn.executescript(
                """
CREATE TABLE recipe_versions (
    version INTEGER PRIMARY KEY, name TEXT NOT NULL, target_tp REAL NOT NULL,
    max_drift_tp REAL NOT NULL, status TEXT NOT NULL, created_ts INTEGER NOT NULL
);
CREATE TABLE batch_commits (
    sinter_batch_id TEXT PRIMARY KEY, recipe_version INTEGER NOT NULL,
    valid_count INTEGER NOT NULL, mean_tp REAL NOT NULL, var_tp REAL NOT NULL,
    digest_sha256 TEXT NOT NULL, committed_ts INTEGER NOT NULL
);
CREATE TABLE step_checkpoints (
    recipe_version INTEGER PRIMARY KEY, step_index INTEGER NOT NULL,
    revision INTEGER NOT NULL, densify_weight REAL NOT NULL, power_bias REAL NOT NULL,
    decay_factor REAL NOT NULL, updated_ts INTEGER NOT NULL
);
CREATE TABLE quarantined_shards (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sinter_batch_id TEXT NOT NULL,
    shard_id INTEGER NOT NULL, recipe_version INTEGER NOT NULL,
    reason TEXT NOT NULL, deviation_tp REAL NOT NULL, recorded_ts INTEGER NOT NULL,
    UNIQUE(sinter_batch_id, shard_id, recipe_version)
);
CREATE TABLE retracted_pucks (
    puck_code TEXT NOT NULL, sinter_batch_id TEXT NOT NULL,
    recipe_version INTEGER NOT NULL, old_tp REAL NOT NULL,
    reason TEXT NOT NULL, recorded_ts INTEGER NOT NULL,
    PRIMARY KEY(puck_code, sinter_batch_id)
);
INSERT INTO recipe_versions VALUES (1, 'legacy', 16.5, 0.85, 'active', 1);
INSERT INTO step_checkpoints VALUES (1, 0, 0, 1.0, 0.0, 1.0, 1);
INSERT INTO batch_commits VALUES ('LEGACY-1', 1, 4, 16.5, 0.01, 'ab', 100);
"""
            )
            conn.commit()
            conn.close()

            ledger = DentalLedgerService(db_path=db_file)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                self.assertEqual(ledger.get_batch_assessment("LEGACY-1"), "valid")
                board = ledger.release_board(1)
                self.assertEqual(len(board), 1)
                self.assertTrue(board[0].releasable)
                # New tables exist and accept fresh puck bundles end to end.
                self.assertEqual(ledger.count_invalidated(1), 0)
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()

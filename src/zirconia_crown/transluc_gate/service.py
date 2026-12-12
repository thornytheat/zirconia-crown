"""Service facade for translucency drift gating, quarantine, and retractions."""

from __future__ import annotations

import json
import time
from typing import Sequence

from zirconia_crown.cavity_reducer.contracts import CavityReductionReport, ShardAccumState
from zirconia_crown.cavity_reducer.puck_fold import finalize_reduction
from zirconia_crown.cavity_reducer.service import CavityReducerService
from zirconia_crown.dental_ledger.contracts import (
    ASSESSMENT_BLOCKED,
    ASSESSMENT_INVALIDATED,
    ASSESSMENT_RECOMPUTED,
    BatchCommitRecord,
    BatchReplayError,
    CheckpointContentionError,
    CommittedPuckEntry,
    OptimisticLockError,
    PuckNotFoundError,
    QuarantinedShardRecord,
    RetractedPuckRecord,
    StaleVersionError,
)
from zirconia_crown.dental_ledger.service import DentalLedgerService
from zirconia_crown.microwave_step.contracts import StepScheduleConfig, StepUpdateResult
from zirconia_crown.microwave_step.service import MicrowaveStepService
from zirconia_crown.shade_aligner.contracts import AlignedPuckFeature

from .contracts import (
    GateVerdict,
    OnlineRetractionOutcome,
    RecomputedBatchResult,
    RetractionOutcome,
    TranslucencyGatePolicy,
    VersionRecomputeReport,
)
from .crack_policy import (
    compute_clean_cohort_stats,
    deduct_retracted_puck_stats,
    inspect_shards_for_cracks,
)


class TranslucGateService:
    """Enforces active-version isolation, micro-crack quarantine, and drift limits."""

    def __init__(
        self,
        policy: TranslucencyGatePolicy | None = None,
        stepper: MicrowaveStepService | None = None,
        reducer: CavityReducerService | None = None,
    ) -> None:
        self._policy = policy or TranslucencyGatePolicy()
        self._stepper = stepper or MicrowaveStepService()
        self._reducer = reducer or CavityReducerService()

    def evaluate_and_commit(
        self,
        reduction: CavityReductionReport,
        ledger: DentalLedgerService,
        policy: TranslucencyGatePolicy | None = None,
        step_config: StepScheduleConfig | None = None,
        clean_features: Sequence[AlignedPuckFeature] | None = None,
    ) -> GateVerdict:
        """Gate a reduced batch, quarantine cracked shards, and idempotently commit."""
        pol = policy or self._policy
        try:
            active = ledger.assert_version_active(reduction.recipe_version)
        except StaleVersionError:
            return GateVerdict(
                sinter_batch_id=reduction.sinter_batch_id,
                recipe_version=reduction.recipe_version,
                accepted=False,
                status="rejected_stale_version",
                idempotent_replay=False,
                batch_drift_tp=0.0,
                clean_mean_tp=reduction.mean_tp,
                clean_valid_count=reduction.valid_count,
                quarantined_shard_ids=(),
                inspections=(),
                step_update=None,
                digest_sha256=reduction.digest_sha256,
            )

        now_ts = int(time.time())
        shards = reduction.shard_states if reduction.shard_states else (reduction.merged_state,)
        inspections = inspect_shards_for_cracks(shards, target_tp=active.target_tp, policy=pol)
        quarantined_ids = {ins.shard_id for ins in inspections if ins.quarantined}
        for ins in inspections:
            if ins.quarantined:
                ledger.record_quarantine(
                    QuarantinedShardRecord(
                        sinter_batch_id=reduction.sinter_batch_id,
                        shard_id=ins.shard_id,
                        recipe_version=active.version,
                        reason=ins.reason,
                        deviation_tp=ins.deviation_tp,
                        recorded_ts=now_ts,
                    )
                )

        clean_n, clean_mean, clean_var = compute_clean_cohort_stats(shards, quarantined_ids)
        drift_limit = min(pol.max_batch_drift_tp, active.max_drift_tp)
        batch_drift = abs(clean_mean - active.target_tp) if clean_n > 0 else float("inf")
        if clean_n == 0 or batch_drift > drift_limit:
            status = "rejected_empty_after_quarantine" if clean_n == 0 else "rejected_drift_exceeded"
            return GateVerdict(
                sinter_batch_id=reduction.sinter_batch_id,
                recipe_version=active.version,
                accepted=False,
                status=status,
                idempotent_replay=False,
                batch_drift_tp=0.0 if clean_n == 0 else batch_drift,
                clean_mean_tp=clean_mean,
                clean_valid_count=clean_n,
                quarantined_shard_ids=tuple(sorted(quarantined_ids)),
                inspections=tuple(inspections),
                step_update=None,
                digest_sha256=reduction.digest_sha256,
            )

        commit_rec = BatchCommitRecord(
            sinter_batch_id=reduction.sinter_batch_id,
            recipe_version=active.version,
            valid_count=clean_n,
            mean_tp=clean_mean,
            var_tp=clean_var,
            digest_sha256=reduction.digest_sha256,
            committed_ts=now_ts,
        )
        _, created = ledger.commit_batch_idempotent(commit_rec)
        step_res = None
        if created:
            clean_shards = tuple(s for s in shards if s.shard_id not in quarantined_ids)
            clean_report = CavityReductionReport(
                sinter_batch_id=reduction.sinter_batch_id,
                recipe_version=active.version,
                valid_count=clean_n,
                mean_tp=clean_mean,
                var_tp=clean_var,
                std_tp=clean_var**0.5,
                mean_yttria_z=reduction.mean_yttria_z,
                mean_density_z=reduction.mean_density_z,
                mean_power_ratio=reduction.mean_power_ratio,
                mean_temp_delta=reduction.mean_temp_delta,
                weighted_score=reduction.weighted_score,
                digest_sha256=reduction.digest_sha256,
                shard_states=clean_shards,
                merged_state=reduction.merged_state,
            )
            self._persist_clean_pucks(
                ledger=ledger,
                reduction=clean_report,
                clean_features=clean_features,
                quarantined_ids=quarantined_ids,
            )
            step_res = self._stepper.apply_step_and_commit(
                reduction=clean_report,
                ledger=ledger,
                config=step_config,
            )
        return GateVerdict(
            sinter_batch_id=reduction.sinter_batch_id,
            recipe_version=active.version,
            accepted=True,
            status="accepted" if created else "idempotent_replay",
            idempotent_replay=not created,
            batch_drift_tp=batch_drift,
            clean_mean_tp=clean_mean,
            clean_valid_count=clean_n,
            quarantined_shard_ids=tuple(sorted(quarantined_ids)),
            inspections=tuple(inspections),
            step_update=step_res,
            digest_sha256=reduction.digest_sha256,
        )

    def _persist_clean_pucks(
        self,
        ledger: DentalLedgerService,
        reduction: CavityReductionReport,
        clean_features: Sequence[AlignedPuckFeature] | None,
        quarantined_ids: set[int],
    ) -> None:
        """Store minimal per-puck receipts enabling exact online retraction/recompute."""
        if not clean_features:
            return
        entries: list[CommittedPuckEntry] = []
        for feat in clean_features:
            if feat.valid_mask != 1 or feat.shard_id in quarantined_ids:
                continue
            payload = self._reducer.build_puck_entry(feat, reduction.sinter_batch_id)
            entries.append(CommittedPuckEntry(**payload))
        if not entries:
            return
        clean_shards = tuple(s for s in reduction.shard_states if s.shard_id not in quarantined_ids)
        # Persist a self-consistent clean-cohort view: the merged accumulator
        # must equal the merge of the clean shards (and therefore the fold of
        # the persisted entries), never the pre-quarantine full-batch state.
        clean_report = self._reducer.merge_shard_states(clean_shards) if clean_shards else None
        if clean_report is None or clean_report.valid_count == 0:
            return
        clean_merged = clean_report.merged_state
        clean_digest = clean_report.digest_sha256
        merged_json = self._reducer.dump_state(clean_merged)
        shards_json = self._reducer_dump_shards(clean_shards)
        ledger.save_batch_puck_bundle(
            entries=entries,
            merged_state_json=merged_json,
            shard_states_json=shards_json,
            digest_sha256=clean_digest,
            quarantined_shard_ids=tuple(sorted(quarantined_ids)),
        )

    def _reducer_dump_shards(self, shards: Sequence[ShardAccumState]) -> str:
        return json.dumps([self._reducer.dump_state(s) for s in shards], separators=(",", ":"))

    def retract_late_puck(
        self,
        puck_code: str,
        old_tp: float,
        current_state: ShardAccumState,
        reason: str,
        ledger: DentalLedgerService,
    ) -> RetractionOutcome:
        """Apply an idempotent late spectrophotometer retraction without polluting active state."""
        active = ledger.assert_version_active(current_state.recipe_version)
        inserted = ledger.record_retraction(
            RetractedPuckRecord(
                puck_code=puck_code,
                sinter_batch_id=current_state.sinter_batch_id,
                recipe_version=active.version,
                old_tp=old_tp,
                reason=reason,
                recorded_ts=int(time.time()),
            )
        )
        if not inserted:
            n_cur, m_cur, v_cur = compute_clean_cohort_stats((current_state,), set())
            return RetractionOutcome(
                puck_code=puck_code,
                sinter_batch_id=current_state.sinter_batch_id,
                recipe_version=active.version,
                applied=False,
                remaining_valid_count=n_cur,
                adjusted_mean_tp=m_cur,
                adjusted_var_tp=v_cur,
                reason="already_retracted",
            )
        rem_n, adj_mean, adj_var = deduct_retracted_puck_stats(current_state, old_tp)
        return RetractionOutcome(
            puck_code=puck_code,
            sinter_batch_id=current_state.sinter_batch_id,
            recipe_version=active.version,
            applied=True,
            remaining_valid_count=rem_n,
            adjusted_mean_tp=adj_mean,
            adjusted_var_tp=adj_var,
            reason=reason,
        )

    def retract_committed_puck(
        self,
        puck_code: str,
        sinter_batch_id: str,
        reason: str,
        ledger: DentalLedgerService,
        expected_tp: float | None = None,
    ) -> OnlineRetractionOutcome:
        """Withdraw a bad puck from a committed batch online, without blocking reporting.

        The operation is O(1) per retraction: exact Decimal deduction from the
        persisted accumulator, idempotent retraction flow, taint marking of the
        same-version downstream lineage, and an immediate release-board refresh.
        Recipe rollback isolation is preserved because every mutation is scoped
        to the batch's own recipe version and never touches another version.
        """
        with ledger.writer_guard():
            bundle = ledger.get_batch_puck_bundle(sinter_batch_id)
            if bundle is None:
                raise PuckNotFoundError(
                    f"committed batch {sinter_batch_id} has no replayable puck ledger"
                )
            entry = ledger.get_committed_puck(puck_code, sinter_batch_id)
            if entry is None:
                existing = ledger.list_retractions(sinter_batch_id=sinter_batch_id)
                if any(r.puck_code == puck_code for r in existing):
                    return self._build_idempotent_retraction(
                        puck_code=puck_code,
                        bundle=bundle,
                        ledger=ledger,
                        reason="already_retracted",
                    )
                raise PuckNotFoundError(
                    f"puck {puck_code} is not part of committed batch {sinter_batch_id}"
                )
            if expected_tp is not None and abs(float(expected_tp) - entry.translucency_tp) > 1e-9:
                raise PuckNotFoundError(
                    f"puck {puck_code} TP {entry.translucency_tp} does not match expected {expected_tp}"
                )

            inserted = ledger.record_retraction(
                RetractedPuckRecord(
                    puck_code=puck_code,
                    sinter_batch_id=sinter_batch_id,
                    recipe_version=entry.recipe_version,
                    old_tp=entry.translucency_tp,
                    reason=reason,
                    recorded_ts=int(time.time()),
                )
            )
            if not inserted:
                return self._build_idempotent_retraction(
                    puck_code=puck_code,
                    bundle=bundle,
                    ledger=ledger,
                    reason="already_retracted",
                )

            merged = self._reducer.load_state(bundle.merged_state_json)
            shard_states = [self._reducer.load_state(raw) for raw in self._load_shard_json(bundle)]
            updated_merged = self._reducer.retract_ledgered_puck(
                merged,
                old_tp=entry.translucency_tp,
                weighted_score=entry.weighted_score,
                feature_hash_hex=entry.feature_hash_hex,
            )
            updated_shards: list[ShardAccumState] = []
            for state in shard_states:
                if state.shard_id == entry.shard_id:
                    updated_shards.append(
                        self._reducer.retract_ledgered_puck(
                            state,
                            old_tp=entry.translucency_tp,
                            weighted_score=entry.weighted_score,
                            feature_hash_hex=entry.feature_hash_hex,
                        )
                    )
                else:
                    updated_shards.append(state)

            report = self._reducer.rebuild_from_entries(
                [e for e in bundle.entries if e.puck_code != puck_code],
                sinter_batch_id=sinter_batch_id,
                recipe_version=entry.recipe_version,
            )
            if report.valid_count > 0 and report.digest_sha256 != self._digest_of(updated_merged, updated_shards):
                raise BatchReplayError(
                    f"retraction digest mismatch on batch {sinter_batch_id}; lineage left untouched"
                )

            ledger.delete_committed_puck_entry(puck_code, sinter_batch_id)
            ledger.save_batch_puck_bundle(
                entries=[e for e in bundle.entries if e.puck_code != puck_code],
                merged_state_json=self._reducer.dump_state(updated_merged),
                shard_states_json=self._reducer_dump_shards(updated_shards),
                digest_sha256=report.digest_sha256,
                quarantined_shard_ids=bundle.quarantined_shard_ids,
            )
            commit = ledger.get_batch_commit(sinter_batch_id)
            assert commit is not None
            ledger.update_batch_commit(
                sinter_batch_id=sinter_batch_id,
                valid_count=report.valid_count,
                mean_tp=report.mean_tp,
                var_tp=report.var_tp,
                digest_sha256=report.digest_sha256,
                assessment_status=ASSESSMENT_INVALIDATED,
            )
            rowid = ledger.get_batch_commit_rowid(sinter_batch_id)
            assert rowid is not None
            held = ledger.mark_batches_invalidated(
                recipe_version=entry.recipe_version,
                from_rowid=rowid,
            )
            summary = ledger.get_release_summary(recipe_version=entry.recipe_version)
            return OnlineRetractionOutcome(
                puck_code=puck_code,
                sinter_batch_id=sinter_batch_id,
                recipe_version=entry.recipe_version,
                applied=True,
                reason=reason,
                remaining_valid_count=report.valid_count,
                adjusted_mean_tp=report.mean_tp,
                adjusted_var_tp=report.var_tp,
                adjusted_weighted_score=report.weighted_score,
                adjusted_digest_sha256=report.digest_sha256,
                downstream_held_batches=max(0, held - 1),
                releasable_batches=summary["releasable_batches"],
                batch_empty=report.valid_count == 0,
            )

    # Max whole-pass restarts when concurrent reporting advances the checkpoint.
    _MAX_RECOMPUTE_PASSES = 4

    def recompute_version(
        self,
        recipe_version: int,
        ledger: DentalLedgerService,
        policy: TranslucencyGatePolicy | None = None,
        step_config: StepScheduleConfig | None = None,
    ) -> VersionRecomputeReport:
        """Stream-replay tainted commits so ledger/checkpoint/review sheets agree.

        Only accumulators persisted per batch are touched (O(1) memory per
        batch, no raw puck history retained). New reporting keeps working
        concurrently; if a new batch advances the checkpoint mid-pass, the
        whole pass restarts from identity so the SGD trajectory matches an
        exact from-scratch survivor replay instead of splicing onto a
        contaminated checkpoint. Recomputation is allowed on inactive
        (rolled-back) versions to repair their historical lineage.
        """
        pol = policy or self._policy
        with ledger.writer_guard():
            recipe = self._require_recipe(recipe_version, ledger)
            drift_limit = min(pol.max_batch_drift_tp, recipe.max_drift_tp)
            for pass_index in range(1, self._MAX_RECOMPUTE_PASSES + 1):
                checkpoint = ledger.reset_checkpoint(recipe_version)
                commits = ledger.list_committed_batches(recipe_version=recipe_version)
                results: list[RecomputedBatchResult] = []
                blocked: list[str] = []
                contention = False
                for commit in commits:
                    bundle = ledger.get_batch_puck_bundle(commit.sinter_batch_id)
                    if bundle is None:
                        raise BatchReplayError(
                            f"batch {commit.sinter_batch_id} lacks persisted accumulators"
                        )
                    report = self._reducer.rebuild_from_entries(
                        bundle.entries,
                        sinter_batch_id=commit.sinter_batch_id,
                        recipe_version=recipe_version,
                    )
                    shard_states = [
                        self._reducer.load_state(raw) for raw in self._load_shard_json(bundle)
                    ]
                    drift = (
                        abs(report.mean_tp - recipe.target_tp)
                        if report.valid_count > 0
                        else float("inf")
                    )
                    if report.valid_count == 0 or drift > drift_limit:
                        ledger.update_batch_commit(
                            sinter_batch_id=commit.sinter_batch_id,
                            valid_count=report.valid_count,
                            mean_tp=report.mean_tp,
                            var_tp=report.var_tp,
                            digest_sha256=report.digest_sha256,
                            assessment_status=ASSESSMENT_BLOCKED,
                        )
                        blocked.append(commit.sinter_batch_id)
                        results.append(
                            RecomputedBatchResult(
                                sinter_batch_id=commit.sinter_batch_id,
                                recipe_version=recipe_version,
                                assessment_status=ASSESSMENT_BLOCKED,
                                valid_count=report.valid_count,
                                mean_tp=report.mean_tp,
                                var_tp=report.var_tp,
                                digest_sha256=report.digest_sha256,
                                batch_drift_tp=0.0 if report.valid_count == 0 else drift,
                                step_index=checkpoint.step_index,
                                checkpoint_revision=checkpoint.revision,
                                step_update=None,
                            )
                        )
                        continue

                    clean_report = CavityReductionReport(
                        sinter_batch_id=commit.sinter_batch_id,
                        recipe_version=recipe_version,
                        valid_count=report.valid_count,
                        mean_tp=report.mean_tp,
                        var_tp=report.var_tp,
                        std_tp=report.std_tp,
                        mean_yttria_z=report.mean_yttria_z,
                        mean_density_z=report.mean_density_z,
                        mean_power_ratio=report.mean_power_ratio,
                        mean_temp_delta=report.mean_temp_delta,
                        weighted_score=report.weighted_score,
                        digest_sha256=report.digest_sha256,
                        shard_states=tuple(shard_states),
                        merged_state=report.merged_state,
                    )
                    try:
                        step_res = self._advance_checkpoint(
                            clean_report=clean_report,
                            recipe=recipe,
                            ledger=ledger,
                            step_config=step_config,
                        )
                    except CheckpointContentionError:
                        contention = True
                        break
                    checkpoint = step_res.checkpoint or checkpoint
                    ledger.update_batch_commit(
                        sinter_batch_id=commit.sinter_batch_id,
                        valid_count=report.valid_count,
                        mean_tp=report.mean_tp,
                        var_tp=report.var_tp,
                        digest_sha256=report.digest_sha256,
                        assessment_status=ASSESSMENT_RECOMPUTED,
                    )
                    results.append(
                        RecomputedBatchResult(
                            sinter_batch_id=commit.sinter_batch_id,
                            recipe_version=recipe_version,
                            assessment_status=ASSESSMENT_RECOMPUTED,
                            valid_count=report.valid_count,
                            mean_tp=report.mean_tp,
                            var_tp=report.var_tp,
                            digest_sha256=report.digest_sha256,
                            batch_drift_tp=drift,
                            step_index=checkpoint.step_index,
                            checkpoint_revision=checkpoint.revision,
                            step_update=step_res,
                        )
                    )
                if contention:
                    continue
                summary = ledger.get_release_summary(recipe_version=recipe_version)
                pending = tuple(
                    e.sinter_batch_id
                    for e in ledger.release_board(recipe_version=recipe_version)
                    if e.assessment_status == ASSESSMENT_INVALIDATED
                )
                return VersionRecomputeReport(
                    recipe_version=recipe_version,
                    recomputed_batches=len(commits) - len(blocked),
                    blocked_batches=tuple(blocked),
                    final_step_index=checkpoint.step_index,
                    final_revision=checkpoint.revision,
                    releasable_batches=summary["releasable_batches"],
                    held_batches=summary["held_batches"],
                    results=tuple(results),
                    digest_verified=True,
                    passes=pass_index,
                    pending_batches=pending,
                )
            raise BatchReplayError(
                f"recipe v{recipe_version} recompute exceeded {self._MAX_RECOMPUTE_PASSES} "
                "passes due to concurrent checkpoint advances"
            )

    def _advance_checkpoint(
        self,
        clean_report: CavityReductionReport,
        recipe,
        ledger: DentalLedgerService,
        step_config: StepScheduleConfig | None,
    ) -> StepUpdateResult:
        """Advance one logical step; a stale revision means the pass must restart."""
        current_cp = ledger.get_checkpoint(recipe.version)
        preview = self._stepper.preview_step_update(
            reduction=clean_report,
            recipe=recipe,
            checkpoint=current_cp,
            config=step_config,
        )
        try:
            updated_cp = ledger.advance_checkpoint(
                recipe_version=recipe.version,
                expected_rev=current_cp.revision,
                step_index=preview.step_index,
                densify_weight=preview.new_densify_weight,
                power_bias=preview.new_power_bias,
                decay_factor=preview.effective_lr,
            )
        except OptimisticLockError as exc:
            raise CheckpointContentionError(
                f"checkpoint advanced concurrently while recomputing {clean_report.sinter_batch_id}"
            ) from exc
        return StepUpdateResult(
            sinter_batch_id=preview.sinter_batch_id,
            recipe_version=preview.recipe_version,
            step_index=preview.step_index,
            valid_count=preview.valid_count,
            raw_grad_norm=preview.raw_grad_norm,
            clipped_grad_norm=preview.clipped_grad_norm,
            was_clipped=preview.was_clipped,
            effective_lr=preview.effective_lr,
            new_densify_weight=preview.new_densify_weight,
            new_power_bias=preview.new_power_bias,
            checkpoint=updated_cp,
        )

    def _require_recipe(self, recipe_version: int, ledger: DentalLedgerService):
        for version in ledger.list_versions():
            if version.version == recipe_version:
                return version
        raise BatchReplayError(f"recipe version {recipe_version} does not exist")

    def _digest_of(
        self,
        merged: ShardAccumState,
        shards: Sequence[ShardAccumState],
    ) -> str:
        return finalize_reduction(merged, shards).digest_sha256

    def _load_shard_json(self, bundle) -> list[str]:
        return list(json.loads(bundle.shard_states_json))

    def _build_idempotent_retraction(
        self,
        puck_code: str,
        bundle,
        ledger: DentalLedgerService,
        reason: str,
    ) -> OnlineRetractionOutcome:
        report = self._reducer.rebuild_from_entries(
            bundle.entries,
            sinter_batch_id=bundle.sinter_batch_id,
            recipe_version=bundle.recipe_version,
        )
        summary = ledger.get_release_summary(recipe_version=bundle.recipe_version)
        return OnlineRetractionOutcome(
            puck_code=puck_code,
            sinter_batch_id=bundle.sinter_batch_id,
            recipe_version=bundle.recipe_version,
            applied=False,
            reason=reason,
            remaining_valid_count=report.valid_count,
            adjusted_mean_tp=report.mean_tp,
            adjusted_var_tp=report.var_tp,
            adjusted_weighted_score=report.weighted_score,
            adjusted_digest_sha256=report.digest_sha256,
            downstream_held_batches=0,
            releasable_batches=summary["releasable_batches"],
            batch_empty=report.valid_count == 0,
        )

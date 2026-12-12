"""Service facade for translucency drift gating, quarantine, and retractions."""

from __future__ import annotations

import time

from zirconia_crown.cavity_reducer.contracts import CavityReductionReport, ShardAccumState
from zirconia_crown.dental_ledger.contracts import (
    BatchCommitRecord,
    QuarantinedShardRecord,
    RetractedPuckRecord,
    StaleVersionError,
)
from zirconia_crown.dental_ledger.service import DentalLedgerService
from zirconia_crown.microwave_step.contracts import StepScheduleConfig
from zirconia_crown.microwave_step.service import MicrowaveStepService

from .contracts import GateVerdict, RetractionOutcome, TranslucencyGatePolicy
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
    ) -> None:
        self._policy = policy or TranslucencyGatePolicy()
        self._stepper = stepper or MicrowaveStepService()

    def evaluate_and_commit(
        self,
        reduction: CavityReductionReport,
        ledger: DentalLedgerService,
        policy: TranslucencyGatePolicy | None = None,
        step_config: StepScheduleConfig | None = None,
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

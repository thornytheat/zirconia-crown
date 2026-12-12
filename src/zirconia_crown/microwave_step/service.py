"""Service facade for microbatch densification stepping and checkpoint updates."""

from __future__ import annotations

from typing import Sequence

from zirconia_crown.cavity_reducer.contracts import CavityReductionReport, ShardAccumState
from zirconia_crown.dental_ledger.contracts import DensifyCheckpoint, RecipeVersion
from zirconia_crown.dental_ledger.service import DentalLedgerService

from .contracts import MicrobatchGradSum, StepScheduleConfig, StepUpdateResult
from .power_accum import (
    clip_mean_gradient,
    combine_grad_sums,
    magnetron_aging_lr,
    shard_grad_contribution,
)


class MicrowaveStepService:
    """Accumulates microbatch densification gradients and commits logical steps."""

    def __init__(self, default_config: StepScheduleConfig | None = None) -> None:
        self._config = default_config or StepScheduleConfig()

    def accumulate_shards(
        self,
        shard_states: Sequence[ShardAccumState],
        recipe: RecipeVersion,
        checkpoint: DensifyCheckpoint,
    ) -> MicrobatchGradSum:
        """Accumulate exact gradient sums across arbitrary microbatch/shard partitions."""
        parts = [
            shard_grad_contribution(shard, recipe=recipe, checkpoint=checkpoint)
            for shard in shard_states
        ]
        return combine_grad_sums(parts, recipe_version=recipe.version)

    def preview_step_update(
        self,
        reduction: CavityReductionReport,
        recipe: RecipeVersion,
        checkpoint: DensifyCheckpoint,
        config: StepScheduleConfig | None = None,
    ) -> StepUpdateResult:
        """Compute deterministic parameter update without mutating persistent state."""
        cfg = config or self._config
        sources = reduction.shard_states if reduction.shard_states else (reduction.merged_state,)
        accum = self.accumulate_shards(sources, recipe=recipe, checkpoint=checkpoint)
        gw, gb, raw_norm, clipped_norm, was_clipped = clip_mean_gradient(
            accum, max_grad_norm=cfg.max_grad_norm
        )
        eff_lr = magnetron_aging_lr(checkpoint.step_index, cfg)
        new_weight = checkpoint.densify_weight - eff_lr * gw
        new_bias = checkpoint.power_bias - eff_lr * gb
        return StepUpdateResult(
            sinter_batch_id=reduction.sinter_batch_id,
            recipe_version=recipe.version,
            step_index=checkpoint.step_index + 1,
            valid_count=accum.valid_count,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=eff_lr,
            new_densify_weight=new_weight,
            new_power_bias=new_bias,
            checkpoint=None,
        )

    def apply_step_and_commit(
        self,
        reduction: CavityReductionReport,
        ledger: DentalLedgerService,
        config: StepScheduleConfig | None = None,
    ) -> StepUpdateResult:
        """Validate active recipe version, step densification params, and advance WAL checkpoint."""
        recipe = ledger.assert_version_active(reduction.recipe_version)
        current_cp = ledger.get_checkpoint(recipe.version)
        preview = self.preview_step_update(
            reduction=reduction,
            recipe=recipe,
            checkpoint=current_cp,
            config=config,
        )
        updated_cp = ledger.advance_checkpoint(
            recipe_version=recipe.version,
            expected_rev=current_cp.revision,
            step_index=preview.step_index,
            densify_weight=preview.new_densify_weight,
            power_bias=preview.new_power_bias,
            decay_factor=preview.effective_lr,
        )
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

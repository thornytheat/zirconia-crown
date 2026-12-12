"""Service facade for cross-batch powder feature scaling and mask alignment."""

from __future__ import annotations

from zirconia_crown.dental_ledger.contracts import RecipeVersion
from zirconia_crown.puck_collector.contracts import CollectionPlan, TrayMicrobatch

from .contracts import AlignedMicrobatch, AlignedPuckFeature, PowderScaleProfile
from .powder_norm import align_single_puck, fit_cohort_profile


class ShadeAlignerService:
    """Fits batch-invariant scaling profiles and enforces zero-contribution masks."""

    def fit_profile(
        self,
        plan: CollectionPlan,
        recipe: RecipeVersion | None = None,
    ) -> PowderScaleProfile:
        """Fit a deterministic scaling profile across all pucks in a collection plan."""
        all_pucks = [puck for mb in plan.microbatches for puck in mb.pucks]
        recipe_ver = recipe.version if recipe is not None else plan.recipe_version
        return fit_cohort_profile(all_pucks, recipe_version=recipe_ver)

    def align_microbatch(
        self,
        microbatch: TrayMicrobatch,
        profile: PowderScaleProfile,
    ) -> AlignedMicrobatch:
        """Scale one tray microbatch while isolating padded slots and sentinels."""
        aligned: list[AlignedPuckFeature] = []
        active_count = 0
        isolated_count = 0
        padded_count = 0
        for puck, mask_bit in zip(microbatch.pucks, microbatch.valid_mask):
            feat = align_single_puck(
                puck=puck,
                mask_bit=mask_bit,
                shard_id=microbatch.shard_id,
                profile=profile,
            )
            aligned.append(feat)
            if mask_bit == 0 or puck.is_pad:
                padded_count += 1
            elif feat.is_sentinel_isolated:
                isolated_count += 1
            else:
                active_count += 1
        return AlignedMicrobatch(
            microbatch_index=microbatch.microbatch_index,
            shard_id=microbatch.shard_id,
            sinter_batch_id=microbatch.sinter_batch_id,
            recipe_version=microbatch.recipe_version,
            features=tuple(aligned),
            active_count=active_count,
            isolated_sentinel_count=isolated_count,
            padded_count=padded_count,
        )

    def align_plan(
        self,
        plan: CollectionPlan,
        profile: PowderScaleProfile | None = None,
        recipe: RecipeVersion | None = None,
    ) -> tuple[PowderScaleProfile, list[AlignedMicrobatch]]:
        """Fit (or reuse) scaling profile and align every microbatch in the plan."""
        resolved = profile if profile is not None else self.fit_profile(plan, recipe=recipe)
        aligned_batches = [
            self.align_microbatch(mb, resolved) for mb in plan.microbatches
        ]
        return resolved, aligned_batches

"""Service facade for cross-cavity deterministic puck translucency reduction."""

from __future__ import annotations

from typing import Sequence

from zirconia_crown.puck_collector.contracts import CollectionPlan
from zirconia_crown.shade_aligner.contracts import AlignedMicrobatch, PowderScaleProfile
from zirconia_crown.shade_aligner.service import ShadeAlignerService

from .contracts import CavityReductionReport, ShardAccumState
from .puck_fold import (
    empty_shard_state,
    finalize_reduction,
    fold_aligned_microbatch,
    merge_accum_states,
    retract_tp_from_state,
)


class CavityReducerService:
    """Reduces aligned microwave tray microbatches with five-mode numerical invariance."""

    def reduce_microbatches(
        self,
        aligned_batches: Sequence[AlignedMicrobatch],
    ) -> CavityReductionReport:
        """Fold each microbatch, merge per cavity shard, then merge globally."""
        if not aligned_batches:
            empty = empty_shard_state(shard_id=0, sinter_batch_id="", recipe_version=0)
            return finalize_reduction(empty, ())
        per_shard: dict[int, ShardAccumState] = {}
        for mb in aligned_batches:
            folded = fold_aligned_microbatch(mb)
            if mb.shard_id not in per_shard:
                per_shard[mb.shard_id] = folded
            else:
                per_shard[mb.shard_id] = merge_accum_states(
                    per_shard[mb.shard_id], folded, target_shard_id=mb.shard_id
                )
        ordered_shards = [per_shard[sid] for sid in sorted(per_shard.keys())]
        merged = ordered_shards[0]
        for shard_state in ordered_shards[1:]:
            merged = merge_accum_states(merged, shard_state, target_shard_id=0)
        return finalize_reduction(merged, ordered_shards)

    def reduce_from_plan(
        self,
        plan: CollectionPlan,
        aligner: ShadeAlignerService,
        profile: PowderScaleProfile | None = None,
    ) -> CavityReductionReport:
        """Align a collection plan and compute its batch-invariant reduction."""
        _, aligned = aligner.align_plan(plan, profile=profile)
        return self.reduce_microbatches(aligned)

    def merge_shard_states(
        self,
        states: Sequence[ShardAccumState],
    ) -> CavityReductionReport:
        """Merge pre-folded cavity shard states regardless of arrival order."""
        if not states:
            empty = empty_shard_state(shard_id=0, sinter_batch_id="", recipe_version=0)
            return finalize_reduction(empty, ())
        ordered = sorted(states, key=lambda s: s.shard_id)
        merged = ordered[0]
        for state in ordered[1:]:
            merged = merge_accum_states(merged, state, target_shard_id=0)
        return finalize_reduction(merged, ordered)

    def apply_tp_retraction(
        self,
        state: ShardAccumState,
        old_tp: float,
    ) -> CavityReductionReport:
        """Deduct a single retracted puck from an accumulated state."""
        updated = retract_tp_from_state(state, old_tp)
        return finalize_reduction(updated, (updated,))

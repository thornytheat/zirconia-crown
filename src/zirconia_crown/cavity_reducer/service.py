"""Service facade for cross-cavity deterministic puck translucency reduction."""

from __future__ import annotations

from typing import Any, Sequence

from zirconia_crown.puck_collector.contracts import CollectionPlan
from zirconia_crown.shade_aligner.contracts import AlignedMicrobatch, AlignedPuckFeature, PowderScaleProfile
from zirconia_crown.shade_aligner.service import ShadeAlignerService

from .contracts import CavityReductionReport, ShardAccumState
from .puck_fold import (
    _feature_weighted_score,
    _puck_hash_int,
    empty_shard_state,
    finalize_reduction,
    fold_aligned_microbatch,
    fold_puck_entries,
    merge_accum_states,
    retract_puck_from_state,
    retract_tp_from_state,
    state_from_json,
    state_to_json,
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

    @staticmethod
    def build_puck_entry(
        feature: AlignedPuckFeature,
        sinter_batch_id: str,
    ) -> dict[str, Any]:
        """Serialize one clean aligned feature into a ledger-ready puck receipt."""
        # Match the Decimal-domain weighted score used by the fold kernel so a
        # retraction rebuild yields the exact same weighted_score and digest.
        weighted = float(_feature_weighted_score(feature))
        return {
            "puck_code": feature.puck_code,
            "sinter_batch_id": sinter_batch_id,
            "recipe_version": feature.recipe_version,
            "shard_id": feature.shard_id,
            "translucency_tp": feature.translucency_tp,
            "yttria_z": feature.yttria_z,
            "density_z": feature.density_z,
            "power_log_ratio": feature.power_log_ratio,
            "temp_delta_norm": feature.temp_delta_norm,
            "weighted_score": weighted,
            "feature_hash_hex": f"{_puck_hash_int(feature):064x}",
        }

    def retract_ledgered_puck(
        self,
        state: ShardAccumState,
        old_tp: float,
        weighted_score: float,
        feature_hash_hex: str,
    ) -> ShardAccumState:
        """Exact in-place retraction matching a from-scratch fold of survivors."""
        return retract_puck_from_state(
            state,
            old_tp=old_tp,
            weighted_score=weighted_score,
            feature_hash_hex=feature_hash_hex,
        )

    def rebuild_from_entries(
        self,
        entries: Sequence[Any],
        sinter_batch_id: str,
        recipe_version: int,
    ) -> CavityReductionReport:
        """Rebuild a full reduction report from persisted puck receipts only."""
        merged, shard_states = fold_puck_entries(
            entries,
            sinter_batch_id=sinter_batch_id,
            recipe_version=recipe_version,
        )
        return finalize_reduction(merged, shard_states)

    @staticmethod
    def dump_state(state: ShardAccumState) -> str:
        """Canonical JSON serialization of an accumulator for the ledger."""
        return state_to_json(state)

    @staticmethod
    def load_state(raw: str) -> ShardAccumState:
        """Hydrate an accumulator from canonical ledger JSON."""
        return state_from_json(raw)

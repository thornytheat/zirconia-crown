"""Data contracts for deterministic cross-cavity translucency reduction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardAccumState:
    """Division-free exact Decimal sufficient statistics for one cavity shard."""

    shard_id: int
    sinter_batch_id: str
    recipe_version: int
    valid_count: int
    anchor_tp_dec: str
    shifted_tp_sum_dec: str
    shifted_tp_sq_sum_dec: str
    yttria_z_sum_dec: str
    density_z_sum_dec: str
    power_ratio_sum_dec: str
    temp_delta_sum_dec: str
    weighted_score_sum_dec: str
    multiset_hash_hex: str


@dataclass(frozen=True)
class CavityReductionReport:
    """Finalized batch-invariant statistics across all microwave cavity shards."""

    sinter_batch_id: str
    recipe_version: int
    valid_count: int
    mean_tp: float
    var_tp: float
    std_tp: float
    mean_yttria_z: float
    mean_density_z: float
    mean_power_ratio: float
    mean_temp_delta: float
    weighted_score: float
    digest_sha256: str
    shard_states: tuple[ShardAccumState, ...]
    merged_state: ShardAccumState

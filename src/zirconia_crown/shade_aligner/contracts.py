"""Data contracts for zirconia powder feature scaling and sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PowderScaleProfile:
    """Batch-invariant scaling statistics fitted over active zirconia pucks."""

    recipe_version: int
    yttria_mean: float
    yttria_std: float
    density_mean: float
    density_std: float
    power_ref_kw: float
    temp_ref_c: float
    valid_sample_count: int


@dataclass(frozen=True)
class AlignedPuckFeature:
    """Normalized feature vector for one puck with strict zero-contribution mask."""

    puck_code: str
    shard_id: int
    recipe_version: int
    valid_mask: int
    is_sentinel_isolated: bool
    yttria_z: float
    density_z: float
    power_log_ratio: float
    temp_delta_norm: float
    translucency_tp: float
    feature_weight: float


@dataclass(frozen=True)
class AlignedMicrobatch:
    """Scaled microwave tray microbatch ready for deterministic reduction."""

    microbatch_index: int
    shard_id: int
    sinter_batch_id: str
    recipe_version: int
    features: tuple[AlignedPuckFeature, ...]
    active_count: int
    isolated_sentinel_count: int
    padded_count: int

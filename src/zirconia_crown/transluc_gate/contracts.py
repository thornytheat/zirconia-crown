"""Data contracts for translucency drift gating, shard quarantine, and retractions."""

from __future__ import annotations

from dataclasses import dataclass

from zirconia_crown.microwave_step.contracts import StepUpdateResult


@dataclass(frozen=True)
class TranslucencyGatePolicy:
    """Thresholds for inter-batch drift gating and micro-crack shard quarantine."""

    max_shard_deviation_tp: float = 1.6
    mad_z_threshold: float = 3.5
    max_batch_drift_tp: float = 0.85
    channel_weights: tuple[float, ...] = ()


@dataclass(frozen=True)
class ShardInspection:
    """Per-cavity shard quality verdict before batch commit."""

    shard_id: int
    valid_count: int
    shard_mean_tp: float
    deviation_tp: float
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class GateVerdict:
    """Decision record produced by translucency gate evaluation."""

    sinter_batch_id: str
    recipe_version: int
    accepted: bool
    status: str
    idempotent_replay: bool
    batch_drift_tp: float
    clean_mean_tp: float
    clean_valid_count: int
    quarantined_shard_ids: tuple[int, ...]
    inspections: tuple[ShardInspection, ...]
    step_update: StepUpdateResult | None = None
    digest_sha256: str = ""


@dataclass(frozen=True)
class RetractionOutcome:
    """Exact post-retraction statistics after late spectrophotometer re-inspection."""

    puck_code: str
    sinter_batch_id: str
    recipe_version: int
    applied: bool
    remaining_valid_count: int
    adjusted_mean_tp: float
    adjusted_var_tp: float
    reason: str

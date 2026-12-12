"""Data contracts for translucency drift gating, shard quarantine, and retractions."""

from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class OnlineRetractionOutcome:
    """Ledger-consistent result of an online bad-puck withdrawal on a committed batch."""

    puck_code: str
    sinter_batch_id: str
    recipe_version: int
    applied: bool
    reason: str
    remaining_valid_count: int
    adjusted_mean_tp: float
    adjusted_var_tp: float
    adjusted_weighted_score: float
    adjusted_digest_sha256: str
    downstream_held_batches: int
    releasable_batches: int
    batch_empty: bool


@dataclass(frozen=True)
class RecomputedBatchResult:
    """One batch's recomputed statistics during a version lineage replay."""

    sinter_batch_id: str
    recipe_version: int
    assessment_status: str
    valid_count: int
    mean_tp: float
    var_tp: float
    digest_sha256: str
    batch_drift_tp: float
    step_index: int
    checkpoint_revision: int
    step_update: StepUpdateResult | None


@dataclass(frozen=True)
class VersionRecomputeReport:
    """Streaming recomputation summary reconciling ledger, densification, and review sheets."""

    recipe_version: int
    recomputed_batches: int
    blocked_batches: tuple[str, ...]
    final_step_index: int
    final_revision: int
    releasable_batches: int
    held_batches: int
    results: tuple[RecomputedBatchResult, ...] = field(default_factory=tuple)
    digest_verified: bool = True
    passes: int = 1
    pending_batches: tuple[str, ...] = field(default_factory=tuple)

"""Data contracts and errors for the SQLite WAL sintering ledger."""

from __future__ import annotations

from dataclasses import dataclass, field


class LedgerError(Exception):
    """Base error raised by dental ledger persistence operations."""


class OptimisticLockError(LedgerError):
    """Raised when a checkpoint update encounters a stale revision."""


class VersionNotFoundError(LedgerError):
    """Raised when a requested sintering recipe version does not exist."""


class StaleVersionError(LedgerError):
    """Raised when a batch targets a rolled-back or inactive recipe version."""


@dataclass(frozen=True)
class RecipeVersion:
    """Sintering thermal recipe metadata tracked in the ledger."""

    version: int
    name: str
    target_tp: float
    max_drift_tp: float
    status: str
    created_ts: int


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent commit receipt for a finalized sintering batch."""

    sinter_batch_id: str
    recipe_version: int
    valid_count: int
    mean_tp: float
    var_tp: float
    digest_sha256: str
    committed_ts: int


@dataclass(frozen=True)
class DensifyCheckpoint:
    """Versioned densification parameter checkpoint guarded by optimistic lock."""

    recipe_version: int
    step_index: int
    revision: int
    densify_weight: float
    power_bias: float
    decay_factor: float
    updated_ts: int


@dataclass(frozen=True)
class QuarantinedShardRecord:
    """Audit record for a micro-cracked or anomalous cavity shard."""

    sinter_batch_id: str
    shard_id: int
    recipe_version: int
    reason: str
    deviation_tp: float
    recorded_ts: int


@dataclass(frozen=True)
class RetractedPuckRecord:
    """Spectrophotometer late re-inspection retraction entry."""

    puck_code: str
    sinter_batch_id: str
    recipe_version: int
    old_tp: float
    reason: str
    recorded_ts: int


class PuckNotFoundError(LedgerError):
    """Raised when an online retraction targets an unknown committed puck."""


class BatchReplayError(LedgerError):
    """Raised when version recomputation cannot reconcile a tainted lineage."""


class CheckpointContentionError(LedgerError):
    """Raised when a recompute pass meets a concurrent checkpoint advance.

    It signals the caller to restart the whole replay pass rather than
    splicing a step onto a checkpoint whose trajectory has changed.
    """


# Assessment lifecycle for a committed batch after online bad-puck retractions.
ASSESSMENT_VALID = "valid"
ASSESSMENT_INVALIDATED = "invalidated"
ASSESSMENT_RECOMPUTED = "recomputed"
ASSESSMENT_BLOCKED = "blocked"


@dataclass(frozen=True)
class CommittedPuckEntry:
    """Aligned-feature receipt of one clean puck, sufficient to rebuild accumulators."""

    puck_code: str
    sinter_batch_id: str
    recipe_version: int
    shard_id: int
    translucency_tp: float
    yttria_z: float
    density_z: float
    power_log_ratio: float
    temp_delta_norm: float
    weighted_score: float
    feature_hash_hex: str


@dataclass(frozen=True)
class BatchPuckBundle:
    """All committed clean puck receipts of a batch plus its persisted accumulators."""

    sinter_batch_id: str
    recipe_version: int
    entries: list[CommittedPuckEntry]
    merged_state_json: str
    shard_states_json: str
    digest_sha256: str
    quarantined_shard_ids: tuple[int, ...]
    assessment_status: str


@dataclass(frozen=True)
class ReleaseBoardEntry:
    """Per-batch release verdict derived from the invalidated-prefix rule."""

    sinter_batch_id: str
    recipe_version: int
    assessment_status: str
    releasable: bool
    holds: int
    mean_tp: float
    var_tp: float
    valid_count: int
    digest_sha256: str
    committed_ts: int


@dataclass(frozen=True)
class LedgerSnapshot:
    """Read-only snapshot of active version state for inspection and export."""

    active_version: RecipeVersion
    checkpoint: DensifyCheckpoint
    committed_batches: int
    quarantined_shards: list[QuarantinedShardRecord] = field(default_factory=list)
    retracted_pucks: list[RetractedPuckRecord] = field(default_factory=list)

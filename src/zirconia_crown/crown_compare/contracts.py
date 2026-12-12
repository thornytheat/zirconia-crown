"""Data contracts for five-mode equivalence reconciliation and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeSummary:
    """Numerical digest emitted by one execution mode during parity replay."""

    mode_name: str
    valid_count: int
    mean_tp: float
    var_tp: float
    weighted_score: float
    new_densify_weight: float
    new_power_bias: float
    digest_sha256: str


@dataclass(frozen=True)
class FiveModeParityReport:
    """Cross-mode invariance verification across single/micro/full/shuffled/sharded runs."""

    sinter_batch_id: str
    recipe_version: int
    all_aligned: bool
    max_mean_diff: float
    max_var_diff: float
    max_weight_diff: float
    reference_digest: str
    modes: tuple[ModeSummary, ...]


@dataclass(frozen=True)
class BenchmarkReport:
    """Streaming throughput, tail latency, and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    shard_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    digest_sha256: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined replay verifying parity, micro-crack quarantine, and version rollback isolation."""

    five_mode_parity: FiveModeParityReport
    quarantine_triggered: bool
    quarantined_shards: tuple[int, ...]
    stale_version_rejected: bool
    active_version_after_rollback: int

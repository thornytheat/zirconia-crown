"""Data contracts for microbatch densification stepping and magnetron aging decay."""

from __future__ import annotations

from dataclasses import dataclass

from zirconia_crown.dental_ledger.contracts import DensifyCheckpoint


@dataclass(frozen=True)
class StepScheduleConfig:
    """Hyperparameters for global gradient clipping and magnetron aging schedule."""

    base_lr: float = 0.02
    max_grad_norm: float = 1.5
    aging_gamma: float = 0.96
    min_decay_lr: float = 0.002


@dataclass(frozen=True)
class MicrobatchGradSum:
    """Exact Decimal summed densification gradient across one or more shards."""

    recipe_version: int
    valid_count: int
    grad_weight_sum_dec: str
    grad_bias_sum_dec: str


@dataclass(frozen=True)
class StepUpdateResult:
    """Deterministic logical-step update outcome with clip and decay telemetry."""

    sinter_batch_id: str
    recipe_version: int
    step_index: int
    valid_count: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    new_densify_weight: float
    new_power_bias: float
    checkpoint: DensifyCheckpoint | None = None

"""Microbatch gradient accumulation, L2 norm clipping, and magnetron aging kernel."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from zirconia_crown.cavity_reducer.contracts import ShardAccumState
from zirconia_crown.dental_ledger.contracts import DensifyCheckpoint, RecipeVersion

from .contracts import MicrobatchGradSum, StepScheduleConfig

_DEC_PREC = 34


def _dec(val: float | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, str):
        return Decimal(val)
    return Decimal(repr(float(val)))


def shard_grad_contribution(
    shard: ShardAccumState,
    recipe: RecipeVersion,
    checkpoint: DensifyCheckpoint,
) -> MicrobatchGradSum:
    """Compute exact additive gradient sums for one shard without per-microbatch averaging."""
    if shard.valid_count == 0:
        return MicrobatchGradSum(
            recipe_version=recipe.version,
            valid_count=0,
            grad_weight_sum_dec="0",
            grad_bias_sum_dec="0",
        )
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        n = Decimal(shard.valid_count)
        anchor = _dec(shard.anchor_tp_dec)
        tp_sum = n * anchor + _dec(shard.shifted_tp_sum_dec)
        w = _dec(checkpoint.densify_weight)
        b = _dec(checkpoint.power_bias)
        target = _dec(recipe.target_tp)
        residual_sum = n * (w * target + b) - tp_sum
        power_sum = _dec(shard.power_ratio_sum_dec)
        temp_sum = _dec(shard.temp_delta_sum_dec)
        grad_w_sum = (residual_sum / Decimal("10")) + Decimal("0.25") * w * power_sum
        grad_b_sum = (residual_sum / Decimal("10")) + Decimal("0.15") * temp_sum
        return MicrobatchGradSum(
            recipe_version=recipe.version,
            valid_count=shard.valid_count,
            grad_weight_sum_dec=str(grad_w_sum),
            grad_bias_sum_dec=str(grad_b_sum),
        )


def combine_grad_sums(
    parts: Sequence[MicrobatchGradSum],
    recipe_version: int,
) -> MicrobatchGradSum:
    """Sum microbatch gradients exactly across shards before normalizing by total valid count."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        total_n = 0
        gw = Decimal(0)
        gb = Decimal(0)
        for part in parts:
            if part.valid_count == 0:
                continue
            total_n += part.valid_count
            gw += _dec(part.grad_weight_sum_dec)
            gb += _dec(part.grad_bias_sum_dec)
        return MicrobatchGradSum(
            recipe_version=recipe_version,
            valid_count=total_n,
            grad_weight_sum_dec=str(gw),
            grad_bias_sum_dec=str(gb),
        )


def clip_mean_gradient(
    accum: MicrobatchGradSum,
    max_grad_norm: float,
) -> tuple[float, float, float, float, bool]:
    """Normalize by total valid pucks and apply global L2 norm clipping once per step."""
    if accum.valid_count <= 0:
        return 0.0, 0.0, 0.0, 0.0, False
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        n = Decimal(accum.valid_count)
        mean_gw = float(_dec(accum.grad_weight_sum_dec) / n)
        mean_gb = float(_dec(accum.grad_bias_sum_dec) / n)
    raw_norm = math.hypot(mean_gw, mean_gb)
    if max_grad_norm > 0.0 and raw_norm > max_grad_norm:
        scale = max_grad_norm / raw_norm
        clipped_gw = mean_gw * scale
        clipped_gb = mean_gb * scale
        return clipped_gw, clipped_gb, raw_norm, max_grad_norm, True
    return mean_gw, mean_gb, raw_norm, raw_norm, False


def magnetron_aging_lr(step_index: int, config: StepScheduleConfig) -> float:
    """Compute effective step learning rate from magnetron aging schedule per logical step."""
    decayed = config.base_lr * (config.aging_gamma ** max(0, step_index))
    return max(config.min_decay_lr, decayed)

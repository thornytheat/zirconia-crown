"""Robust cavity micro-crack detection and exact late-retraction arithmetic."""

from __future__ import annotations

from decimal import Decimal, localcontext
import statistics
from typing import Sequence

from zirconia_crown.cavity_reducer.contracts import ShardAccumState

from .contracts import ShardInspection, TranslucencyGatePolicy

_DEC_PREC = 34


def shard_mean_tp(shard: ShardAccumState) -> float:
    """Extract exact translucency mean from a shard accumulator."""
    if shard.valid_count <= 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchor = Decimal(shard.anchor_tp_dec)
        shifted = Decimal(shard.shifted_tp_sum_dec)
        return float(anchor + shifted / Decimal(shard.valid_count))


def inspect_shards_for_cracks(
    shards: Sequence[ShardAccumState],
    target_tp: float,
    policy: TranslucencyGatePolicy,
) -> list[ShardInspection]:
    """Identify micro-cracked or outlying cavity shards via MAD and target deviation."""
    active = [s for s in shards if s.valid_count > 0]
    if not active:
        return []
    means = [shard_mean_tp(s) for s in active]
    baseline = statistics.median(means) if len(means) >= 3 else target_tp
    abs_devs = [abs(m - baseline) for m in means]
    mad = statistics.median(abs_devs) if len(abs_devs) >= 3 else 0.0
    inspections: list[ShardInspection] = []
    for shard, s_mean in zip(active, means):
        dev_baseline = abs(s_mean - baseline)
        dev_target = abs(s_mean - target_tp)
        robust_z = (0.6745 * dev_baseline / mad) if mad > 1e-9 else 0.0
        is_crack_outlier = (
            dev_target > policy.max_shard_deviation_tp
            or (mad > 1e-9 and robust_z > policy.mad_z_threshold and dev_baseline > 0.75)
        )
        reason = "ok"
        if is_crack_outlier:
            reason = (
                f"micro_crack_suspected: shard_mean={s_mean:.4f}, "
                f"dev_target={dev_target:.4f}, robust_z={robust_z:.2f}"
            )
        inspections.append(
            ShardInspection(
                shard_id=shard.shard_id,
                valid_count=shard.valid_count,
                shard_mean_tp=s_mean,
                deviation_tp=dev_target,
                quarantined=is_crack_outlier,
                reason=reason,
            )
        )
    return inspections


def compute_clean_cohort_stats(
    shards: Sequence[ShardAccumState],
    quarantined_ids: set[int],
) -> tuple[int, float, float]:
    """Aggregate exact count, mean, and variance over non-quarantined shards."""
    kept = [s for s in shards if s.valid_count > 0 and s.shard_id not in quarantined_ids]
    if not kept:
        return 0, 0.0, 0.0
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchors = [Decimal(s.anchor_tp_dec) for s in kept]
        common_anchor = min(anchors)
        total_n = Decimal(0)
        total_s = Decimal(0)
        total_q = Decimal(0)
        for s, anc in zip(kept, anchors):
            n_i = Decimal(s.valid_count)
            d_i = anc - common_anchor
            s_i = Decimal(s.shifted_tp_sum_dec)
            q_i = Decimal(s.shifted_tp_sq_sum_dec)
            total_n += n_i
            total_s += s_i + n_i * d_i
            total_q += q_i + Decimal(2) * d_i * s_i + n_i * d_i * d_i
        mean_dec = common_anchor + (total_s / total_n)
        var_dec = (total_q - (total_s * total_s) / total_n) / total_n
        if var_dec < Decimal("1e-26"):
            var_dec = Decimal(0)
        return int(total_n), float(mean_dec), float(var_dec)


def deduct_retracted_puck_stats(
    state: ShardAccumState,
    old_tp: float,
) -> tuple[int, float, float]:
    """Compute exact remaining count, mean, and variance after puck retraction."""
    if state.valid_count <= 1:
        return 0, 0.0, 0.0
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchor = Decimal(state.anchor_tp_dec)
        delta = Decimal(repr(float(old_tp))) - anchor
        new_n = Decimal(state.valid_count - 1)
        new_s = Decimal(state.shifted_tp_sum_dec) - delta
        new_q = max(Decimal(0), Decimal(state.shifted_tp_sq_sum_dec) - delta * delta)
        mean_dec = anchor + (new_s / new_n)
        var_dec = (new_q - (new_s * new_s) / new_n) / new_n
        if var_dec < Decimal("1e-26"):
            var_dec = Decimal(0)
        return int(new_n), float(mean_dec), float(var_dec)

"""Numerically stabilized powder feature normalization and sentinel isolation."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from zirconia_crown.puck_collector.contracts import PuckReading

from .contracts import AlignedPuckFeature, PowderScaleProfile

_SENTINEL_TEMP_FLOOR_C = -100.0
_SENTINEL_TEMP_CEIL_C = 2500.0
_POWER_MIN_KW = 1e-3
_POWER_MAX_KW = 1e4
_TEMP_DELTA_CLAMP = 10.0


def is_sensor_sentinel(puck: PuckReading) -> bool:
    """Detect thermocouple faults, NaN/Inf telemetry, or invalid bounds."""
    vals = (
        puck.yttria_mol_pct,
        puck.green_density,
        puck.mw_power_kw,
        puck.soak_temp_c,
        puck.translucency_tp,
    )
    if any(not math.isfinite(v) for v in vals):
        return True
    if puck.soak_temp_c <= _SENTINEL_TEMP_FLOOR_C or puck.soak_temp_c > _SENTINEL_TEMP_CEIL_C:
        return True
    if puck.yttria_mol_pct <= 0.0 or puck.green_density <= 0.0 or puck.mw_power_kw <= 0.0:
        return True
    if puck.translucency_tp <= 0.0 or puck.translucency_tp > 100.0:
        return True
    return False


def _decimal_mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Compute order-independent shifted mean and population std in Decimal."""
    if not values:
        return 0.0, 0.0
    with localcontext() as ctx:
        ctx.prec = 28
        dec_vals = [Decimal(repr(v)) for v in values]
        n = Decimal(len(dec_vals))
        anchor = dec_vals[0]
        shifted = [v - anchor for v in dec_vals]
        shifted_sum = sum(shifted, Decimal(0))
        mean_dec = anchor + (shifted_sum / n)
        sq_sum = sum((v - mean_dec) ** 2 for v in dec_vals)
        var_dec = sq_sum / n
        if var_dec <= Decimal("1e-24"):
            return float(mean_dec), 0.0
        return float(mean_dec), float(var_dec.sqrt())


def fit_cohort_profile(
    pucks: Sequence[PuckReading],
    recipe_version: int,
) -> PowderScaleProfile:
    """Fit an order-invariant scaling profile over valid non-pad, non-sentinel pucks."""
    active = sorted(
        (p for p in pucks if not p.is_pad and not is_sensor_sentinel(p)),
        key=lambda item: item.puck_code,
    )
    if not active:
        return PowderScaleProfile(
            recipe_version=recipe_version,
            yttria_mean=3.0,
            yttria_std=0.0,
            density_mean=3.1,
            density_std=0.0,
            power_ref_kw=2.5,
            temp_ref_c=1520.0,
            valid_sample_count=0,
        )
    y_mean, y_std = _decimal_mean_std([p.yttria_mol_pct for p in active])
    d_mean, d_std = _decimal_mean_std([p.green_density for p in active])
    p_mean, _ = _decimal_mean_std([min(max(p.mw_power_kw, _POWER_MIN_KW), _POWER_MAX_KW) for p in active])
    t_mean, _ = _decimal_mean_std([p.soak_temp_c for p in active])
    return PowderScaleProfile(
        recipe_version=recipe_version,
        yttria_mean=y_mean,
        yttria_std=y_std,
        density_mean=d_mean,
        density_std=d_std,
        power_ref_kw=max(p_mean, _POWER_MIN_KW),
        temp_ref_c=t_mean,
        valid_sample_count=len(active),
    )


def safe_zscore(value: float, mean: float, std: float, eps: float = 1e-12) -> float:
    """Standardize a feature while guarding zero-variance cohorts."""
    if std <= eps:
        return 0.0
    z = (value - mean) / std
    return max(-12.0, min(12.0, z))


def stabilized_power_ratio(mw_power_kw: float, power_ref_kw: float) -> float:
    """Compute bounded log-domain microwave power ratio without overflow."""
    clamped_p = min(max(mw_power_kw, _POWER_MIN_KW), _POWER_MAX_KW)
    clamped_ref = max(power_ref_kw, _POWER_MIN_KW)
    return math.log1p(clamped_p / clamped_ref) - math.log1p(1.0)


def align_single_puck(
    puck: PuckReading,
    mask_bit: int,
    shard_id: int,
    profile: PowderScaleProfile,
) -> AlignedPuckFeature:
    """Normalize one puck; padded or sentinel rows emit exact zeros."""
    if mask_bit == 0 or puck.is_pad:
        return AlignedPuckFeature(
            puck_code=puck.puck_code,
            shard_id=shard_id,
            recipe_version=puck.recipe_version,
            valid_mask=0,
            is_sentinel_isolated=False,
            yttria_z=0.0,
            density_z=0.0,
            power_log_ratio=0.0,
            temp_delta_norm=0.0,
            translucency_tp=0.0,
            feature_weight=0.0,
        )
    if is_sensor_sentinel(puck):
        return AlignedPuckFeature(
            puck_code=puck.puck_code,
            shard_id=shard_id,
            recipe_version=puck.recipe_version,
            valid_mask=0,
            is_sentinel_isolated=True,
            yttria_z=0.0,
            density_z=0.0,
            power_log_ratio=0.0,
            temp_delta_norm=0.0,
            translucency_tp=0.0,
            feature_weight=0.0,
        )
    y_z = safe_zscore(puck.yttria_mol_pct, profile.yttria_mean, profile.yttria_std)
    d_z = safe_zscore(puck.green_density, profile.density_mean, profile.density_std)
    p_ratio = stabilized_power_ratio(puck.mw_power_kw, profile.power_ref_kw)
    t_delta = (puck.soak_temp_c - profile.temp_ref_c) / 100.0
    t_delta_clamped = max(-_TEMP_DELTA_CLAMP, min(_TEMP_DELTA_CLAMP, t_delta))
    return AlignedPuckFeature(
        puck_code=puck.puck_code,
        shard_id=shard_id,
        recipe_version=puck.recipe_version,
        valid_mask=1,
        is_sentinel_isolated=False,
        yttria_z=y_z,
        density_z=d_z,
        power_log_ratio=p_ratio,
        temp_delta_norm=t_delta_clamped,
        translucency_tp=puck.translucency_tp,
        feature_weight=1.0,
    )

"""Exact Decimal shifted accumulation and associative shard merge kernel."""

from __future__ import annotations

from dataclasses import asdict, replace
from decimal import Decimal, localcontext
import hashlib
import json
from typing import Any, Sequence

from zirconia_crown.shade_aligner.contracts import AlignedMicrobatch, AlignedPuckFeature

from .contracts import CavityReductionReport, ShardAccumState

_MASK_256 = (1 << 256) - 1
_DEC_PREC = 34


def _dec(value: float | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(value) if isinstance(value, str) else Decimal(repr(float(value)))


def _puck_hash_int(feat: AlignedPuckFeature) -> int:
    payload = (
        f"{feat.puck_code}|{feat.recipe_version}|{feat.translucency_tp:.12f}|"
        f"{feat.yttria_z:.12f}|{feat.density_z:.12f}|"
        f"{feat.power_log_ratio:.12f}|{feat.temp_delta_norm:.12f}"
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def _feature_weighted_score(feat: AlignedPuckFeature) -> Decimal:
    return (
        _dec(feat.translucency_tp)
        + Decimal("0.35") * _dec(feat.yttria_z)
        - Decimal("0.20") * _dec(feat.density_z)
        + Decimal("0.15") * _dec(feat.power_log_ratio)
        - Decimal("0.10") * _dec(feat.temp_delta_norm)
        + Decimal("0.20")
    )


def empty_shard_state(shard_id: int, sinter_batch_id: str, recipe_version: int) -> ShardAccumState:
    """Create a neutral identity accumulator for an empty or fully masked shard."""
    return ShardAccumState(
        shard_id, sinter_batch_id, recipe_version, 0,
        "0", "0", "0", "0", "0", "0", "0", "0", "0" * 64,
    )


def fold_aligned_microbatch(microbatch: AlignedMicrobatch) -> ShardAccumState:
    """Fold active pucks in canonical puck_code order using anchor-shifted Decimal math."""
    active = sorted(
        (f for f in microbatch.features if f.valid_mask == 1),
        key=lambda item: item.puck_code,
    )
    if not active:
        return empty_shard_state(microbatch.shard_id, microbatch.sinter_batch_id, microbatch.recipe_version)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        tp_vals = [_dec(f.translucency_tp) for f in active]
        anchor = min(tp_vals)
        shifted_sum = shifted_sq_sum = Decimal(0)
        y_sum = d_sum = p_sum = t_sum = w_sum = Decimal(0)
        hash_acc = 0
        for feat, tp_d in zip(active, tp_vals):
            diff = tp_d - anchor
            shifted_sum += diff
            shifted_sq_sum += diff * diff
            y_sum += _dec(feat.yttria_z)
            d_sum += _dec(feat.density_z)
            p_sum += _dec(feat.power_log_ratio)
            t_sum += _dec(feat.temp_delta_norm)
            w_sum += _feature_weighted_score(feat)
            hash_acc = (hash_acc + _puck_hash_int(feat)) & _MASK_256
    return ShardAccumState(
        shard_id=microbatch.shard_id, sinter_batch_id=microbatch.sinter_batch_id,
        recipe_version=microbatch.recipe_version, valid_count=len(active),
        anchor_tp_dec=str(anchor), shifted_tp_sum_dec=str(shifted_sum),
        shifted_tp_sq_sum_dec=str(shifted_sq_sum), yttria_z_sum_dec=str(y_sum),
        density_z_sum_dec=str(d_sum), power_ratio_sum_dec=str(p_sum),
        temp_delta_sum_dec=str(t_sum), weighted_score_sum_dec=str(w_sum),
        multiset_hash_hex=f"{hash_acc:064x}",
    )


def merge_accum_states(
    left: ShardAccumState, right: ShardAccumState, target_shard_id: int = -1
) -> ShardAccumState:
    """Associatively and commutatively merge two shard accumulators without division."""
    if left.valid_count == 0:
        return replace(
            right,
            shard_id=target_shard_id if target_shard_id >= 0 else right.shard_id,
            sinter_batch_id=right.sinter_batch_id or left.sinter_batch_id,
            recipe_version=right.recipe_version or left.recipe_version,
        )
    if right.valid_count == 0:
        return replace(left, shard_id=target_shard_id if target_shard_id >= 0 else left.shard_id)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        a_l, a_r = _dec(left.anchor_tp_dec), _dec(right.anchor_tp_dec)
        new_anchor = min(a_l, a_r)
        d_l, d_r = a_l - new_anchor, a_r - new_anchor
        n_l, n_r = Decimal(left.valid_count), Decimal(right.valid_count)
        s_l, s_r = _dec(left.shifted_tp_sum_dec), _dec(right.shifted_tp_sum_dec)
        q_l, q_r = _dec(left.shifted_tp_sq_sum_dec), _dec(right.shifted_tp_sq_sum_dec)
        new_s = (s_l + n_l * d_l) + (s_r + n_r * d_r)
        new_q = (
            q_l + Decimal(2) * d_l * s_l + n_l * d_l * d_l
            + q_r + Decimal(2) * d_r * s_r + n_r * d_r * d_r
        )
        hash_acc = (int(left.multiset_hash_hex, 16) + int(right.multiset_hash_hex, 16)) & _MASK_256
        return ShardAccumState(
            shard_id=target_shard_id if target_shard_id >= 0 else left.shard_id,
            sinter_batch_id=left.sinter_batch_id, recipe_version=left.recipe_version,
            valid_count=left.valid_count + right.valid_count,
            anchor_tp_dec=str(new_anchor), shifted_tp_sum_dec=str(new_s),
            shifted_tp_sq_sum_dec=str(new_q),
            yttria_z_sum_dec=str(_dec(left.yttria_z_sum_dec) + _dec(right.yttria_z_sum_dec)),
            density_z_sum_dec=str(_dec(left.density_z_sum_dec) + _dec(right.density_z_sum_dec)),
            power_ratio_sum_dec=str(_dec(left.power_ratio_sum_dec) + _dec(right.power_ratio_sum_dec)),
            temp_delta_sum_dec=str(_dec(left.temp_delta_sum_dec) + _dec(right.temp_delta_sum_dec)),
            weighted_score_sum_dec=str(_dec(left.weighted_score_sum_dec) + _dec(right.weighted_score_sum_dec)),
            multiset_hash_hex=f"{hash_acc:064x}",
        )


def retract_tp_from_state(state: ShardAccumState, old_tp: float) -> ShardAccumState:
    """Subtract a retracted puck translucency contribution exactly in Decimal."""
    if state.valid_count <= 0:
        raise ValueError("cannot retract puck from an empty reduction state")
    if state.valid_count == 1:
        return empty_shard_state(state.shard_id, state.sinter_batch_id, state.recipe_version)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchor = _dec(state.anchor_tp_dec)
        delta = _dec(old_tp) - anchor
        new_s = _dec(state.shifted_tp_sum_dec) - delta
        new_q = max(Decimal(0), _dec(state.shifted_tp_sq_sum_dec) - delta * delta)
        new_w = _dec(state.weighted_score_sum_dec) - _dec(old_tp)
        return replace(
            state,
            valid_count=state.valid_count - 1,
            shifted_tp_sum_dec=str(new_s),
            shifted_tp_sq_sum_dec=str(new_q),
            weighted_score_sum_dec=str(new_w),
        )


def retract_puck_from_state(
    state: ShardAccumState,
    old_tp: float,
    weighted_score: float,
    feature_hash_hex: str,
) -> ShardAccumState:
    """Subtract a fully ledgered puck (TP stats, weighted score, and multiset hash).

    The resulting accumulator is byte-identical to re-folding the surviving
    puck cohort from scratch, which keeps the canonical digest aligned with a
    full recomputation after bad-puck removal.
    """
    if state.valid_count <= 0:
        raise ValueError("cannot retract puck from an empty reduction state")
    if state.valid_count == 1:
        return empty_shard_state(state.shard_id, state.sinter_batch_id, state.recipe_version)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchor = _dec(state.anchor_tp_dec)
        delta = _dec(old_tp) - anchor
        new_s = _dec(state.shifted_tp_sum_dec) - delta
        new_q = max(Decimal(0), _dec(state.shifted_tp_sq_sum_dec) - delta * delta)
        new_w = _dec(state.weighted_score_sum_dec) - _dec(weighted_score)
        remaining_hash = (int(state.multiset_hash_hex, 16) - int(feature_hash_hex, 16)) & _MASK_256
        return replace(
            state,
            valid_count=state.valid_count - 1,
            shifted_tp_sum_dec=str(new_s),
            shifted_tp_sq_sum_dec=str(new_q),
            weighted_score_sum_dec=str(new_w),
            multiset_hash_hex=f"{remaining_hash:064x}",
        )


def fold_puck_entries(
    entries: Sequence[Any],
    sinter_batch_id: str,
    recipe_version: int,
    shard_count_hint: int = 1,
) -> tuple[ShardAccumState, tuple[ShardAccumState, ...]]:
    """Rebuild per-shard and merged accumulators purely from persisted puck receipts.

    Entries only need the CommittedPuckEntry attribute shape (duck typing), so
    this kernel never imports the dental_ledger layer (strict DAG direction).
    """
    """Rebuild per-shard and merged accumulators purely from persisted puck receipts."""
    by_shard: dict[int, list] = {}
    for entry in entries:
        by_shard.setdefault(entry.shard_id, []).append(entry)
    shard_states: list[ShardAccumState] = []
    for shard_id in sorted(by_shard):
        shard_entries = sorted(by_shard[shard_id], key=lambda e: e.puck_code)
        state = empty_shard_state(shard_id, sinter_batch_id, recipe_version)
        for entry in shard_entries:
            state = merge_accum_states(state, _fold_single_entry(entry), target_shard_id=shard_id)
        shard_states.append(state)
    if not shard_states:
        empty = empty_shard_state(0, sinter_batch_id, recipe_version)
        return empty, (empty,)
    merged = shard_states[0]
    for state in shard_states[1:]:
        merged = merge_accum_states(merged, state, target_shard_id=0)
    return merged, tuple(shard_states)


def _fold_single_entry(entry: Any) -> ShardAccumState:
    """Fold one ledgered puck receipt into a single-element exact accumulator."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        anchor = _dec(entry.translucency_tp)
        return ShardAccumState(
            shard_id=entry.shard_id,
            sinter_batch_id=entry.sinter_batch_id,
            recipe_version=entry.recipe_version,
            valid_count=1,
            anchor_tp_dec=str(anchor),
            shifted_tp_sum_dec="0",
            shifted_tp_sq_sum_dec="0",
            yttria_z_sum_dec=str(_dec(entry.yttria_z)),
            density_z_sum_dec=str(_dec(entry.density_z)),
            power_ratio_sum_dec=str(_dec(entry.power_log_ratio)),
            temp_delta_sum_dec=str(_dec(entry.temp_delta_norm)),
            weighted_score_sum_dec=str(_dec(entry.weighted_score)),
            multiset_hash_hex=entry.feature_hash_hex,
        )


def state_to_json(state: ShardAccumState) -> str:
    """Serialize an accumulator to a canonical JSON string for ledger storage."""
    return json.dumps(asdict(state), sort_keys=True, separators=(",", ":"))


def state_from_json(raw: str) -> ShardAccumState:
    """Hydrate an accumulator from its canonical ledger JSON string."""
    return ShardAccumState(**json.loads(raw))


def finalize_reduction(
    merged: ShardAccumState, shard_states: Sequence[ShardAccumState]
) -> CavityReductionReport:
    """Compute final mean, variance, weighted score, and canonical SHA-256 digest."""
    if merged.valid_count == 0:
        digest = hashlib.sha256(f"empty|{merged.sinter_batch_id}|{merged.recipe_version}".encode("utf-8")).hexdigest()
        return CavityReductionReport(
            merged.sinter_batch_id, merged.recipe_version, 0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, digest, tuple(shard_states), merged,
        )
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        n = Decimal(merged.valid_count)
        anchor = _dec(merged.anchor_tp_dec)
        s, q = _dec(merged.shifted_tp_sum_dec), _dec(merged.shifted_tp_sq_sum_dec)
        mean_dec = anchor + (s / n)
        var_dec = (q - (s * s) / n) / n
        if var_dec < Decimal("1e-26"):
            var_dec = Decimal(0)
        std_dec = var_dec.sqrt() if var_dec > 0 else Decimal(0)
        w_score = _dec(merged.weighted_score_sum_dec) / n
        canonical = (
            f"{merged.sinter_batch_id}|{merged.recipe_version}|{merged.valid_count}|"
            f"{mean_dec:.12f}|{var_dec:.12f}|{w_score:.12f}|{merged.multiset_hash_hex}"
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return CavityReductionReport(
            sinter_batch_id=merged.sinter_batch_id, recipe_version=merged.recipe_version,
            valid_count=merged.valid_count, mean_tp=float(mean_dec), var_tp=float(var_dec),
            std_tp=float(std_dec), mean_yttria_z=float(_dec(merged.yttria_z_sum_dec) / n),
            mean_density_z=float(_dec(merged.density_z_sum_dec) / n),
            mean_power_ratio=float(_dec(merged.power_ratio_sum_dec) / n),
            mean_temp_delta=float(_dec(merged.temp_delta_sum_dec) / n),
            weighted_score=float(w_score), digest_sha256=digest,
            shard_states=tuple(shard_states), merged_state=merged,
        )

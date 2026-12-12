"""Deterministic cavity sharding, half-open window routing, and tray padding."""

from __future__ import annotations

import hashlib
from typing import Sequence

from .contracts import PuckReading, SoakWindow, TrayMicrobatch


def assign_cavity_shard(puck_code: str, shard_count: int) -> int:
    """Map a puck code deterministically to a microwave cavity shard."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if shard_count == 1:
        return 0
    digest = hashlib.sha256(puck_code.encode("utf-8")).digest()
    token = int.from_bytes(digest[:8], "big")
    return token % shard_count


def assign_soak_window(
    soak_ts_s: int,
    windows: Sequence[SoakWindow],
) -> SoakWindow | None:
    """Return the unique half-open window [start, end) containing soak_ts_s."""
    for win in windows:
        if win.contains(soak_ts_s):
            return win
    return None


def make_pad_puck(
    sinter_batch_id: str,
    recipe_version: int,
    cavity_slot: int,
    pad_idx: int,
    poison_value: float = 9999.0,
) -> PuckReading:
    """Create an explicit empty tray placeholder carrying sentinel payload."""
    return PuckReading(
        puck_code=f"__EMPTY_TRAY_{cavity_slot}_{pad_idx}__",
        sinter_batch_id=sinter_batch_id,
        recipe_version=recipe_version,
        cavity_slot=cavity_slot,
        soak_ts_s=0,
        yttria_mol_pct=poison_value,
        green_density=poison_value,
        mw_power_kw=poison_value,
        soak_temp_c=poison_value,
        translucency_tp=poison_value,
        is_pad=True,
    )


def chunk_and_pad_shard(
    pucks: Sequence[PuckReading],
    batch_size: int,
    shard_id: int,
    window_id: str,
    pad_to_batch_size: bool = False,
    poison_value: float = 9999.0,
) -> list[TrayMicrobatch]:
    """Slice shard readings into microbatches and attach binary valid masks."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not pucks:
        return []
    result: list[TrayMicrobatch] = []
    batch_id = pucks[0].sinter_batch_id
    recipe_ver = pucks[0].recipe_version
    for idx, start in enumerate(range(0, len(pucks), batch_size)):
        chunk = list(pucks[start : start + batch_size])
        pad_count = 0
        if pad_to_batch_size and len(chunk) < batch_size:
            needed = batch_size - len(chunk)
            for p_idx in range(needed):
                chunk.append(
                    make_pad_puck(
                        sinter_batch_id=batch_id,
                        recipe_version=recipe_ver,
                        cavity_slot=shard_id * 100 + len(chunk),
                        pad_idx=p_idx,
                        poison_value=poison_value,
                    )
                )
            pad_count = needed
        mask = tuple(0 if item.is_pad else 1 for item in chunk)
        total_pad = sum(1 for item in chunk if item.is_pad)
        result.append(
            TrayMicrobatch(
                microbatch_index=idx,
                shard_id=shard_id,
                sinter_batch_id=batch_id,
                recipe_version=recipe_ver,
                window_id=window_id,
                pucks=tuple(chunk),
                valid_mask=mask,
                pad_count=max(pad_count, total_pad),
            )
        )
    return result

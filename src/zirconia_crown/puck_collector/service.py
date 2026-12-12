"""Service facade for microwave tray puck collection and sharding."""

from __future__ import annotations

from typing import Sequence

from .contracts import CollectionPlan, PuckReading, SoakWindow, TrayMicrobatch
from .tray_chunker import assign_cavity_shard, assign_soak_window, chunk_and_pad_shard


class PuckCollectorService:
    """Partitions incoming zirconia pucks into masked tray microbatches."""

    def partition_by_windows(
        self,
        readings: Sequence[PuckReading],
        windows: Sequence[SoakWindow],
    ) -> dict[str, list[PuckReading]]:
        """Group active pucks into half-open [start, end) soak windows."""
        for win in windows:
            if win.end_ts_s <= win.start_ts_s:
                raise ValueError(f"invalid soak window bounds for {win.window_id}")
        grouped: dict[str, list[PuckReading]] = {w.window_id: [] for w in windows}
        for puck in readings:
            if puck.is_pad:
                continue
            matched = assign_soak_window(puck.soak_ts_s, windows)
            if matched is not None:
                grouped[matched.window_id].append(puck)
        return grouped

    def shard_readings(
        self,
        readings: Sequence[PuckReading],
        shard_count: int,
    ) -> dict[int, list[PuckReading]]:
        """Assign readings deterministically to microwave cavity shards."""
        buckets: dict[int, list[PuckReading]] = {sid: [] for sid in range(shard_count)}
        for puck in readings:
            sid = assign_cavity_shard(puck.puck_code, shard_count)
            buckets[sid].append(puck)
        return buckets

    def build_collection_plan(
        self,
        readings: Sequence[PuckReading],
        batch_size: int = 8,
        shard_count: int = 1,
        window: SoakWindow | None = None,
        pad_to_batch_size: bool = False,
        poison_value: float = 9999.0,
    ) -> CollectionPlan:
        """Filter by optional soak window, shard by puck code, and chunk into trays."""
        if not readings:
            return CollectionPlan(
                sinter_batch_id="",
                recipe_version=0,
                total_valid=0,
                total_padded=0,
                dropped_out_of_window=0,
                microbatches=(),
            )
        batch_id = readings[0].sinter_batch_id
        recipe_ver = readings[0].recipe_version
        window_id = window.window_id if window is not None else "all"
        accepted: list[PuckReading] = []
        dropped = 0
        for puck in readings:
            if puck.is_pad:
                accepted.append(puck)
                continue
            if window is not None and not window.contains(puck.soak_ts_s):
                dropped += 1
                continue
            accepted.append(puck)
        sharded = self.shard_readings(accepted, shard_count=shard_count)
        microbatches: list[TrayMicrobatch] = []
        for sid in range(shard_count):
            shard_pucks = sharded[sid]
            if not shard_pucks:
                continue
            microbatches.extend(
                chunk_and_pad_shard(
                    pucks=shard_pucks,
                    batch_size=batch_size,
                    shard_id=sid,
                    window_id=window_id,
                    pad_to_batch_size=pad_to_batch_size,
                    poison_value=poison_value,
                )
            )
        total_valid = sum(mb.valid_count for mb in microbatches)
        total_padded = sum(mb.pad_count for mb in microbatches)
        return CollectionPlan(
            sinter_batch_id=batch_id,
            recipe_version=recipe_ver,
            total_valid=total_valid,
            total_padded=total_padded,
            dropped_out_of_window=dropped,
            microbatches=tuple(microbatches),
        )

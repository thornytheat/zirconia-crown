"""Data contracts for zirconia puck intake, tray padding, and soak windows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PuckReading:
    """Single zirconia dental crown puck telemetry observation."""

    puck_code: str
    sinter_batch_id: str
    recipe_version: int
    cavity_slot: int
    soak_ts_s: int
    yttria_mol_pct: float
    green_density: float
    mw_power_kw: float
    soak_temp_c: float
    translucency_tp: float
    is_pad: bool = False


@dataclass(frozen=True)
class SoakWindow:
    """Half-open thermal soak time window [start_ts_s, end_ts_s)."""

    window_id: str
    start_ts_s: int
    end_ts_s: int

    def contains(self, ts_s: int) -> bool:
        return self.start_ts_s <= ts_s < self.end_ts_s


@dataclass(frozen=True)
class TrayMicrobatch:
    """Fixed-width microwave tray microbatch with explicit valid slot mask."""

    microbatch_index: int
    shard_id: int
    sinter_batch_id: str
    recipe_version: int
    window_id: str
    pucks: tuple[PuckReading, ...]
    valid_mask: tuple[int, ...]
    pad_count: int

    @property
    def valid_count(self) -> int:
        return sum(self.valid_mask)


@dataclass(frozen=True)
class CollectionPlan:
    """Partitioned tray collection output ready for feature scaling."""

    sinter_batch_id: str
    recipe_version: int
    total_valid: int
    total_padded: int
    dropped_out_of_window: int
    microbatches: tuple[TrayMicrobatch, ...]

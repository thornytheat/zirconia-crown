"""Public facade for the cavity_reducer package."""

from .contracts import CavityReductionReport, ShardAccumState
from .service import CavityReducerService

__all__ = [
    "CavityReducerService",
    "CavityReductionReport",
    "ShardAccumState",
]

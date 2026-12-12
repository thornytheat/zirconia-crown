"""Low-level SQLite WAL storage engine for zirconia sintering state."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from .contracts import (
    BatchCommitRecord,
    CommittedPuckEntry,
    DensifyCheckpoint,
    QuarantinedShardRecord,
    RecipeVersion,
    RetractedPuckRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS recipe_versions (
    version INTEGER PRIMARY KEY, name TEXT NOT NULL, target_tp REAL NOT NULL,
    max_drift_tp REAL NOT NULL, status TEXT NOT NULL, created_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_commits (
    sinter_batch_id TEXT PRIMARY KEY, recipe_version INTEGER NOT NULL,
    valid_count INTEGER NOT NULL, mean_tp REAL NOT NULL, var_tp REAL NOT NULL,
    digest_sha256 TEXT NOT NULL, committed_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS step_checkpoints (
    recipe_version INTEGER PRIMARY KEY, step_index INTEGER NOT NULL,
    revision INTEGER NOT NULL, densify_weight REAL NOT NULL, power_bias REAL NOT NULL,
    decay_factor REAL NOT NULL, updated_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS quarantined_shards (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sinter_batch_id TEXT NOT NULL,
    shard_id INTEGER NOT NULL, recipe_version INTEGER NOT NULL,
    reason TEXT NOT NULL, deviation_tp REAL NOT NULL, recorded_ts INTEGER NOT NULL,
    UNIQUE(sinter_batch_id, shard_id, recipe_version)
);
CREATE TABLE IF NOT EXISTS retracted_pucks (
    puck_code TEXT NOT NULL, sinter_batch_id TEXT NOT NULL,
    recipe_version INTEGER NOT NULL, old_tp REAL NOT NULL,
    reason TEXT NOT NULL, recorded_ts INTEGER NOT NULL,
    PRIMARY KEY(puck_code, sinter_batch_id)
);
CREATE TABLE IF NOT EXISTS batch_puck_entries (
    puck_code TEXT NOT NULL, sinter_batch_id TEXT NOT NULL,
    recipe_version INTEGER NOT NULL, shard_id INTEGER NOT NULL,
    translucency_tp REAL NOT NULL, yttria_z REAL NOT NULL, density_z REAL NOT NULL,
    power_log_ratio REAL NOT NULL, temp_delta_norm REAL NOT NULL,
    weighted_score REAL NOT NULL, feature_hash_hex TEXT NOT NULL,
    PRIMARY KEY(puck_code, sinter_batch_id)
);
CREATE TABLE IF NOT EXISTS batch_accum_states (
    sinter_batch_id TEXT PRIMARY KEY, recipe_version INTEGER NOT NULL,
    merged_state_json TEXT NOT NULL, shard_states_json TEXT NOT NULL,
    digest_sha256 TEXT NOT NULL, quarantined_shard_ids TEXT NOT NULL
);
"""

# Additive migrations for ledger files created before online retraction support.
_MIGRATIONS = (
    (
        "batch_commits",
        "assessment_status",
        "ALTER TABLE batch_commits ADD COLUMN assessment_status TEXT NOT NULL DEFAULT 'valid';",
    ),
)


class SqliteWalStore:
    """Thin WAL-enabled SQLite wrapper with row hydration helpers."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        self._apply_migrations()

    def _apply_migrations(self) -> None:
        """Idempotently add columns introduced after the initial environment snapshot."""
        for table, column, ddl in _MIGRATIONS:
            cols = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table});").fetchall()}
            if column not in cols:
                self._conn.execute(ddl)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @property
    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "memory"

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            yield self._conn
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def row_to_version(r: sqlite3.Row) -> RecipeVersion:
        return RecipeVersion(int(r["version"]), str(r["name"]), float(r["target_tp"]), float(r["max_drift_tp"]), str(r["status"]), int(r["created_ts"]))

    @staticmethod
    def row_to_commit(r: sqlite3.Row) -> BatchCommitRecord:
        return BatchCommitRecord(str(r["sinter_batch_id"]), int(r["recipe_version"]), int(r["valid_count"]), float(r["mean_tp"]), float(r["var_tp"]), str(r["digest_sha256"]), int(r["committed_ts"]))

    @staticmethod
    def row_to_checkpoint(r: sqlite3.Row) -> DensifyCheckpoint:
        return DensifyCheckpoint(int(r["recipe_version"]), int(r["step_index"]), int(r["revision"]), float(r["densify_weight"]), float(r["power_bias"]), float(r["decay_factor"]), int(r["updated_ts"]))

    @staticmethod
    def row_to_quarantine(r: sqlite3.Row) -> QuarantinedShardRecord:
        return QuarantinedShardRecord(str(r["sinter_batch_id"]), int(r["shard_id"]), int(r["recipe_version"]), str(r["reason"]), float(r["deviation_tp"]), int(r["recorded_ts"]))

    @staticmethod
    def row_to_retraction(r: sqlite3.Row) -> RetractedPuckRecord:
        return RetractedPuckRecord(str(r["puck_code"]), str(r["sinter_batch_id"]), int(r["recipe_version"]), float(r["old_tp"]), str(r["reason"]), int(r["recorded_ts"]))

    @staticmethod
    def row_to_puck_entry(r: sqlite3.Row) -> CommittedPuckEntry:
        return CommittedPuckEntry(
            puck_code=str(r["puck_code"]),
            sinter_batch_id=str(r["sinter_batch_id"]),
            recipe_version=int(r["recipe_version"]),
            shard_id=int(r["shard_id"]),
            translucency_tp=float(r["translucency_tp"]),
            yttria_z=float(r["yttria_z"]),
            density_z=float(r["density_z"]),
            power_log_ratio=float(r["power_log_ratio"]),
            temp_delta_norm=float(r["temp_delta_norm"]),
            weighted_score=float(r["weighted_score"]),
            feature_hash_hex=str(r["feature_hash_hex"]),
        )

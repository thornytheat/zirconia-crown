"""Service facade for recipe version governance, checkpoints, and WAL commits."""

from __future__ import annotations

import threading
import time

from .contracts import (
    BatchCommitRecord,
    DensifyCheckpoint,
    LedgerError,
    LedgerSnapshot,
    OptimisticLockError,
    QuarantinedShardRecord,
    RecipeVersion,
    RetractedPuckRecord,
    StaleVersionError,
    VersionNotFoundError,
)
from .ledger_wal import SqliteWalStore


class DentalLedgerService:
    """Thread-safe service coordinating sintering versions and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = SqliteWalStore(db_path=db_path)
        self._lock = threading.RLock()
        row = self._store.connection.execute("SELECT COUNT(*) AS cnt FROM recipe_versions;").fetchone()
        if row and int(row["cnt"]) == 0:
            self.register_version(1, "3Y-TZP-1520C-Baseline", 16.5, 0.85, activate=True)

    @property
    def journal_mode(self) -> str:
        return self._store.journal_mode

    def register_version(
        self, version: int, name: str, target_tp: float, max_drift_tp: float, activate: bool = False
    ) -> RecipeVersion:
        if version <= 0:
            raise LedgerError("recipe version must be a positive integer")
        now_ts = int(time.time())
        status = "active" if activate else "staged"
        with self._lock, self._store.transaction() as conn:
            if activate:
                conn.execute("UPDATE recipe_versions SET status = 'superseded' WHERE status = 'active';")
            conn.execute(
                "INSERT INTO recipe_versions(version, name, target_tp, max_drift_tp, status, created_ts) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(version) DO UPDATE SET "
                "name=excluded.name, target_tp=excluded.target_tp, max_drift_tp=excluded.max_drift_tp, "
                "status=excluded.status;",
                (version, name, float(target_tp), float(max_drift_tp), status, now_ts),
            )
            conn.execute(
                "INSERT OR IGNORE INTO step_checkpoints(recipe_version, step_index, revision, "
                "densify_weight, power_bias, decay_factor, updated_ts) VALUES (?, 0, 0, 1.0, 0.0, 1.0, ?);",
                (version, now_ts),
            )
            row = conn.execute("SELECT * FROM recipe_versions WHERE version = ?;", (version,)).fetchone()
        return self._store.row_to_version(row)

    def get_active_version(self) -> RecipeVersion:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT * FROM recipe_versions WHERE status = 'active' ORDER BY version DESC LIMIT 1;"
            ).fetchone()
            if row is None:
                raise VersionNotFoundError("no active sintering recipe version found")
            return self._store.row_to_version(row)

    def list_versions(self) -> list[RecipeVersion]:
        with self._lock:
            rows = self._store.connection.execute("SELECT * FROM recipe_versions ORDER BY version ASC;").fetchall()
            return [self._store.row_to_version(r) for r in rows]

    def rollback_to_version(self, target_version: int) -> RecipeVersion:
        with self._lock, self._store.transaction() as conn:
            if conn.execute("SELECT 1 FROM recipe_versions WHERE version = ?;", (target_version,)).fetchone() is None:
                raise VersionNotFoundError(f"recipe version {target_version} does not exist")
            conn.execute("UPDATE recipe_versions SET status = 'rolled_back' WHERE version > ?;", (target_version,))
            conn.execute(
                "UPDATE recipe_versions SET status = 'superseded' WHERE version < ? AND status = 'active';",
                (target_version,),
            )
            conn.execute("UPDATE recipe_versions SET status = 'active' WHERE version = ?;", (target_version,))
            row = conn.execute("SELECT * FROM recipe_versions WHERE version = ?;", (target_version,)).fetchone()
        return self._store.row_to_version(row)

    def assert_version_active(self, recipe_version: int) -> RecipeVersion:
        active = self.get_active_version()
        if recipe_version != active.version:
            raise StaleVersionError(f"batch targets recipe v{recipe_version}, active is v{active.version}")
        return active

    def commit_batch_idempotent(self, record: BatchCommitRecord) -> tuple[BatchCommitRecord, bool]:
        with self._lock, self._store.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM batch_commits WHERE sinter_batch_id = ?;", (record.sinter_batch_id,)
            ).fetchone()
            if existing is not None:
                cached = self._store.row_to_commit(existing)
                if cached.recipe_version != record.recipe_version or cached.digest_sha256 != record.digest_sha256:
                    raise LedgerError(f"conflicting recommit for batch {record.sinter_batch_id}")
                return cached, False
            conn.execute(
                "INSERT INTO batch_commits(sinter_batch_id, recipe_version, valid_count, mean_tp, "
                "var_tp, digest_sha256, committed_ts) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (
                    record.sinter_batch_id, record.recipe_version, record.valid_count,
                    record.mean_tp, record.var_tp, record.digest_sha256, record.committed_ts,
                ),
            )
        return record, True

    def get_batch_commit(self, sinter_batch_id: str) -> BatchCommitRecord | None:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT * FROM batch_commits WHERE sinter_batch_id = ?;", (sinter_batch_id,)
            ).fetchone()
            return self._store.row_to_commit(row) if row is not None else None

    def get_checkpoint(self, recipe_version: int) -> DensifyCheckpoint:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT * FROM step_checkpoints WHERE recipe_version = ?;", (recipe_version,)
            ).fetchone()
            if row is None:
                raise VersionNotFoundError(f"no checkpoint initialized for recipe v{recipe_version}")
            return self._store.row_to_checkpoint(row)

    def advance_checkpoint(
        self, recipe_version: int, expected_rev: int, step_index: int,
        densify_weight: float, power_bias: float, decay_factor: float,
    ) -> DensifyCheckpoint:
        now_ts = int(time.time())
        with self._lock, self._store.transaction() as conn:
            cur = conn.execute(
                "UPDATE step_checkpoints SET step_index = ?, revision = revision + 1, densify_weight = ?, "
                "power_bias = ?, decay_factor = ?, updated_ts = ? WHERE recipe_version = ? AND revision = ?;",
                (int(step_index), float(densify_weight), float(power_bias), float(decay_factor),
                 now_ts, int(recipe_version), int(expected_rev)),
            )
            if cur.rowcount == 0:
                raise OptimisticLockError(f"checkpoint revision conflict on v{recipe_version} expected rev={expected_rev}")
            row = conn.execute("SELECT * FROM step_checkpoints WHERE recipe_version = ?;", (recipe_version,)).fetchone()
        return self._store.row_to_checkpoint(row)

    def record_quarantine(self, record: QuarantinedShardRecord) -> None:
        with self._lock, self._store.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO quarantined_shards(sinter_batch_id, shard_id, recipe_version, "
                "reason, deviation_tp, recorded_ts) VALUES (?, ?, ?, ?, ?, ?);",
                (record.sinter_batch_id, record.shard_id, record.recipe_version,
                 record.reason, record.deviation_tp, record.recorded_ts),
            )

    def list_quarantines(self, recipe_version: int | None = None) -> list[QuarantinedShardRecord]:
        with self._lock:
            sql = "SELECT * FROM quarantined_shards ORDER BY id ASC;" if recipe_version is None else "SELECT * FROM quarantined_shards WHERE recipe_version = ? ORDER BY id ASC;"
            rows = self._store.connection.execute(sql, () if recipe_version is None else (recipe_version,)).fetchall()
            return [self._store.row_to_quarantine(r) for r in rows]

    def record_retraction(self, record: RetractedPuckRecord) -> bool:
        with self._lock, self._store.transaction() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO retracted_pucks(puck_code, sinter_batch_id, recipe_version, old_tp, reason, recorded_ts) VALUES (?, ?, ?, ?, ?, ?);",
                (record.puck_code, record.sinter_batch_id, record.recipe_version, record.old_tp, record.reason, record.recorded_ts),
            )
            return cur.rowcount > 0

    def list_retractions(self, sinter_batch_id: str | None = None) -> list[RetractedPuckRecord]:
        with self._lock:
            sql = "SELECT * FROM retracted_pucks ORDER BY recorded_ts ASC, puck_code ASC;" if sinter_batch_id is None else "SELECT * FROM retracted_pucks WHERE sinter_batch_id = ? ORDER BY puck_code ASC;"
            rows = self._store.connection.execute(sql, () if sinter_batch_id is None else (sinter_batch_id,)).fetchall()
            return [self._store.row_to_retraction(r) for r in rows]

    def export_snapshot(self) -> LedgerSnapshot:
        with self._lock:
            active = self.get_active_version()
            checkpoint = self.get_checkpoint(active.version)
            row = self._store.connection.execute(
                "SELECT COUNT(*) AS cnt FROM batch_commits WHERE recipe_version = ?;", (active.version,)
            ).fetchone()
            return LedgerSnapshot(
                active_version=active,
                checkpoint=checkpoint,
                committed_batches=int(row["cnt"]) if row else 0,
                quarantined_shards=self.list_quarantines(recipe_version=active.version),
                retracted_pucks=[r for r in self.list_retractions() if r.recipe_version == active.version],
            )

    def close(self) -> None:
        with self._lock:
            self._store.close()

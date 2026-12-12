"""Service facade for recipe version governance, checkpoints, and WAL commits."""

from __future__ import annotations

from contextlib import contextmanager
import threading
import time
from typing import Any, Iterator

from .contracts import (
    ASSESSMENT_BLOCKED,
    ASSESSMENT_INVALIDATED,
    ASSESSMENT_RECOMPUTED,
    ASSESSMENT_VALID,
    BatchCommitRecord,
    BatchPuckBundle,
    CommittedPuckEntry,
    DensifyCheckpoint,
    LedgerError,
    LedgerSnapshot,
    OptimisticLockError,
    QuarantinedShardRecord,
    RecipeVersion,
    ReleaseBoardEntry,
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
        # Re-entrant guard serializing online retractions with version recompute.
        self._writer_lock = threading.RLock()
        row = self._store.connection.execute("SELECT COUNT(*) AS cnt FROM recipe_versions;").fetchone()
        if row and int(row["cnt"]) == 0:
            self.register_version(1, "3Y-TZP-1520C-Baseline", 16.5, 0.85, activate=True)

    @contextmanager
    def writer_guard(self) -> Iterator[None]:
        """Serialize mutating governance operations (retraction vs. recompute)."""
        with self._writer_lock:
            yield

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
                "var_tp, digest_sha256, committed_ts, assessment_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (
                    record.sinter_batch_id, record.recipe_version, record.valid_count,
                    record.mean_tp, record.var_tp, record.digest_sha256, record.committed_ts,
                    ASSESSMENT_VALID,
                ),
            )
        return record, True

    def get_batch_commit_rowid(self, sinter_batch_id: str) -> int | None:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT rowid FROM batch_commits WHERE sinter_batch_id = ?;",
                (sinter_batch_id,),
            ).fetchone()
            return int(row["rowid"]) if row is not None else None

    def get_batch_assessment(self, sinter_batch_id: str) -> str | None:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT assessment_status FROM batch_commits WHERE sinter_batch_id = ?;",
                (sinter_batch_id,),
            ).fetchone()
            return str(row["assessment_status"]) if row is not None else None

    def update_batch_commit(
        self,
        sinter_batch_id: str,
        valid_count: int,
        mean_tp: float,
        var_tp: float,
        digest_sha256: str,
        assessment_status: str,
    ) -> None:
        """Overwrite recomputed batch statistics and assessment lifecycle state."""
        with self._lock, self._store.transaction() as conn:
            cur = conn.execute(
                "UPDATE batch_commits SET valid_count = ?, mean_tp = ?, var_tp = ?, "
                "digest_sha256 = ?, assessment_status = ? WHERE sinter_batch_id = ?;",
                (int(valid_count), float(mean_tp), float(var_tp), str(digest_sha256),
                 str(assessment_status), sinter_batch_id),
            )
            if cur.rowcount == 0:
                raise LedgerError(f"unknown batch commit {sinter_batch_id}")

    def mark_batches_invalidated(self, recipe_version: int, from_rowid: int) -> int:
        """Mark this version's commits at/after a retraction as pending recomputation.

        rowid is the monotonic commit order; same-second commits before the
        retracted batch must stay releasable.
        """
        with self._lock, self._store.transaction() as conn:
            cur = conn.execute(
                "UPDATE batch_commits SET assessment_status = ? WHERE recipe_version = ? "
                "AND rowid >= ? AND assessment_status != ?;",
                (ASSESSMENT_INVALIDATED, int(recipe_version), int(from_rowid), ASSESSMENT_BLOCKED),
            )
            return int(cur.rowcount)

    def save_batch_puck_bundle(
        self,
        entries: list[CommittedPuckEntry],
        merged_state_json: str,
        shard_states_json: str,
        digest_sha256: str,
        quarantined_shard_ids: tuple[int, ...],
    ) -> None:
        """Persist clean puck receipts and exact accumulators alongside a commit."""
        if not entries:
            return
        batch_id = entries[0].sinter_batch_id
        recipe_ver = entries[0].recipe_version
        with self._lock, self._store.transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO batch_puck_entries(puck_code, sinter_batch_id, recipe_version, "
                "shard_id, translucency_tp, yttria_z, density_z, power_log_ratio, temp_delta_norm, "
                "weighted_score, feature_hash_hex) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                [
                    (
                        e.puck_code, e.sinter_batch_id, e.recipe_version, e.shard_id,
                        e.translucency_tp, e.yttria_z, e.density_z, e.power_log_ratio,
                        e.temp_delta_norm, e.weighted_score, e.feature_hash_hex,
                    )
                    for e in entries
                ],
            )
            conn.execute(
                "INSERT OR REPLACE INTO batch_accum_states(sinter_batch_id, recipe_version, "
                "merged_state_json, shard_states_json, digest_sha256, quarantined_shard_ids) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                (
                    batch_id, recipe_ver, merged_state_json, shard_states_json,
                    digest_sha256, ",".join(str(s) for s in sorted(quarantined_shard_ids)),
                ),
            )

    def get_committed_puck(self, puck_code: str, sinter_batch_id: str) -> CommittedPuckEntry | None:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT * FROM batch_puck_entries WHERE puck_code = ? AND sinter_batch_id = ?;",
                (puck_code, sinter_batch_id),
            ).fetchone()
            return self._store.row_to_puck_entry(row) if row is not None else None

    def get_batch_puck_bundle(self, sinter_batch_id: str) -> BatchPuckBundle | None:
        with self._lock:
            state_row = self._store.connection.execute(
                "SELECT * FROM batch_accum_states WHERE sinter_batch_id = ?;",
                (sinter_batch_id,),
            ).fetchone()
            if state_row is None:
                return None
            entry_rows = self._store.connection.execute(
                "SELECT * FROM batch_puck_entries WHERE sinter_batch_id = ? ORDER BY shard_id ASC, puck_code ASC;",
                (sinter_batch_id,),
            ).fetchall()
            commit_row = self._store.connection.execute(
                "SELECT assessment_status FROM batch_commits WHERE sinter_batch_id = ?;",
                (sinter_batch_id,),
            ).fetchone()
            raw_q = str(state_row["quarantined_shard_ids"])
            quarantined = tuple(int(part) for part in raw_q.split(",") if part != "")
            return BatchPuckBundle(
                sinter_batch_id=sinter_batch_id,
                recipe_version=int(state_row["recipe_version"]),
                entries=[self._store.row_to_puck_entry(r) for r in entry_rows],
                merged_state_json=str(state_row["merged_state_json"]),
                shard_states_json=str(state_row["shard_states_json"]),
                digest_sha256=str(state_row["digest_sha256"]),
                quarantined_shard_ids=quarantined,
                assessment_status=str(commit_row["assessment_status"]) if commit_row is not None else ASSESSMENT_VALID,
            )

    def delete_committed_puck_entry(self, puck_code: str, sinter_batch_id: str) -> None:
        with self._lock, self._store.transaction() as conn:
            conn.execute(
                "DELETE FROM batch_puck_entries WHERE puck_code = ? AND sinter_batch_id = ?;",
                (puck_code, sinter_batch_id),
            )

    def list_committed_batches(self, recipe_version: int | None = None) -> list[BatchCommitRecord]:
        with self._lock:
            if recipe_version is None:
                rows = self._store.connection.execute(
                    "SELECT * FROM batch_commits ORDER BY rowid ASC;"
                ).fetchall()
            else:
                rows = self._store.connection.execute(
                    "SELECT * FROM batch_commits WHERE recipe_version = ? ORDER BY rowid ASC;",
                    (recipe_version,),
                ).fetchall()
            return [self._store.row_to_commit(r) for r in rows]

    def reset_checkpoint(self, recipe_version: int) -> DensifyCheckpoint:
        """Restore a version's densification checkpoint to its initial identity values."""
        now_ts = int(time.time())
        with self._lock, self._store.transaction() as conn:
            cur = conn.execute(
                "UPDATE step_checkpoints SET step_index = 0, revision = revision + 1, "
                "densify_weight = 1.0, power_bias = 0.0, decay_factor = 1.0, updated_ts = ? "
                "WHERE recipe_version = ?;",
                (now_ts, int(recipe_version)),
            )
            if cur.rowcount == 0:
                raise VersionNotFoundError(f"no checkpoint initialized for recipe v{recipe_version}")
            row = conn.execute(
                "SELECT * FROM step_checkpoints WHERE recipe_version = ?;", (recipe_version,)
            ).fetchone()
        return self._store.row_to_checkpoint(row)

    def release_board(self, recipe_version: int | None = None) -> list[ReleaseBoardEntry]:
        """Compute per-batch release eligibility from the invalidated-prefix rule.

        A batch remains releasable while no invalidated (not-yet-recomputed)
        batch exists at or before it within the same recipe version. New
        reporting never blocks: only batches whose lineage is tainted are held.
        """
        with self._lock:
            sql = (
                "SELECT bc.*, "
                "(SELECT COUNT(*) FROM batch_commits sub WHERE sub.recipe_version = bc.recipe_version "
                "AND sub.assessment_status = ? AND sub.rowid <= bc.rowid) AS holds "
                "FROM batch_commits bc "
                + ("WHERE bc.recipe_version = ? " if recipe_version is not None else "")
                + "ORDER BY bc.rowid ASC;"
            )
            params: tuple[Any, ...] = (ASSESSMENT_INVALIDATED,)
            if recipe_version is not None:
                params = (ASSESSMENT_INVALIDATED, int(recipe_version))
            rows = self._store.connection.execute(sql, params).fetchall()
            board: list[ReleaseBoardEntry] = []
            for r in rows:
                holds = int(r["holds"])
                status = str(r["assessment_status"])
                releasable = holds == 0 and status != ASSESSMENT_BLOCKED
                board.append(
                    ReleaseBoardEntry(
                        sinter_batch_id=str(r["sinter_batch_id"]),
                        recipe_version=int(r["recipe_version"]),
                        assessment_status=status,
                        releasable=releasable,
                        holds=holds,
                        mean_tp=float(r["mean_tp"]),
                        var_tp=float(r["var_tp"]),
                        valid_count=int(r["valid_count"]),
                        digest_sha256=str(r["digest_sha256"]),
                        committed_ts=int(r["committed_ts"]),
                    )
                )
            return board

    def count_invalidated(self, recipe_version: int) -> int:
        with self._lock:
            row = self._store.connection.execute(
                "SELECT COUNT(*) AS cnt FROM batch_commits WHERE recipe_version = ? "
                "AND assessment_status = ?;",
                (recipe_version, ASSESSMENT_INVALIDATED),
            ).fetchone()
            return int(row["cnt"]) if row else 0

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

    def get_release_summary(self, recipe_version: int | None = None) -> dict[str, int]:
        """Compact counters driving the system-level release decision."""
        board = self.release_board(recipe_version=recipe_version)
        return {
            "total_batches": len(board),
            "releasable_batches": sum(1 for e in board if e.releasable),
            "held_batches": sum(1 for e in board if not e.releasable),
            "invalidated_batches": sum(1 for e in board if e.assessment_status == ASSESSMENT_INVALIDATED),
            "blocked_batches": sum(1 for e in board if e.assessment_status == ASSESSMENT_BLOCKED),
            "recomputed_batches": sum(1 for e in board if e.assessment_status == ASSESSMENT_RECOMPUTED),
        }

    def close(self) -> None:
        with self._lock:
            self._store.close()

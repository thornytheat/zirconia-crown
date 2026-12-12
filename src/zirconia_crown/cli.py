"""Command-line entrypoint for zirconia crown sintering alignment diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from zirconia_crown.crown_compare.service import CrownCompareService
from zirconia_crown.dental_ledger.service import DentalLedgerService
from zirconia_crown.http_api import create_http_server


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end microwave sintering demo and return JSON diagnostics."""
    compare = CrownCompareService()
    ledger = DentalLedgerService(db_path=db_path)
    try:
        active = ledger.get_active_version()
        cp_before = ledger.get_checkpoint(active.version)
        cohort = compare.generate_synthetic_cohort(
            count=24,
            sinter_batch_id="DEMO-SINTER-1711",
            recipe_version=active.version,
            base_tp=active.target_tp,
        )
        parity = compare.run_five_mode_parity(
            readings=cohort,
            recipe=active,
            checkpoint=cp_before,
            micro_batch_size=4,
            shard_count=3,
        )
        reduction, verdict = compare.run_pipeline_batch(
            readings=cohort,
            ledger=ledger,
            batch_size=6,
            shard_count=3,
            pad_to_batch_size=True,
        )
        snapshot = ledger.export_snapshot()
        return {
            "command": "demo",
            "sinter_batch_id": verdict.sinter_batch_id,
            "active_version": snapshot.active_version.version,
            "active_recipe_name": snapshot.active_version.name,
            "valid_pucks": reduction.valid_count,
            "mean_tp": round(reduction.mean_tp, 6),
            "var_tp": round(reduction.var_tp, 8),
            "batch_drift_tp": round(verdict.batch_drift_tp, 6),
            "quarantine_count": len(snapshot.quarantined_shards),
            "checkpoint_revision": snapshot.checkpoint.revision,
            "five_mode_aligned": parity.all_aligned,
            "reconcile_digest": parity.reference_digest,
        }
    finally:
        ledger.close()


def run_bench(items: int, batch_size: int, shard_count: int) -> dict[str, object]:
    """Run O(N) streaming benchmark and return structured throughput/memory JSON."""
    compare = CrownCompareService()
    report = compare.run_benchmark(
        items=items,
        batch_size=batch_size,
        shard_count=shard_count,
    )
    return {"command": "bench", **asdict(report)}


def run_fault_replay(db_path: str = ":memory:") -> dict[str, object]:
    """Replay five-mode parity, micro-crack quarantine, and version rollback guard."""
    compare = CrownCompareService()
    report = compare.run_fault_replay(db_path=db_path)
    return {
        "command": "fault-replay",
        "five_mode_aligned": report.five_mode_parity.all_aligned,
        "max_mean_diff": report.five_mode_parity.max_mean_diff,
        "max_var_diff": report.five_mode_parity.max_var_diff,
        "max_weight_diff": report.five_mode_parity.max_weight_diff,
        "reference_digest": report.five_mode_parity.reference_digest,
        "quarantine_triggered": report.quarantine_triggered,
        "quarantined_shards": list(report.quarantined_shards),
        "stale_version_rejected": report.stale_version_rejected,
        "active_version_after_rollback": report.active_version_after_rollback,
    }


def run_retraction_replay(db_path: str = ":memory:") -> dict[str, object]:
    """Exercise online bad-puck withdrawal, release board, and stream recompute."""
    compare = CrownCompareService()
    ledger = DentalLedgerService(db_path=db_path)
    try:
        active = ledger.get_active_version()
        batch_ids = ["RETRACT-BATCH-A", "RETRACT-BATCH-B", "RETRACT-BATCH-C"]
        for idx, batch_id in enumerate(batch_ids):
            cohort = compare.generate_synthetic_cohort(
                count=12,
                sinter_batch_id=batch_id,
                recipe_version=active.version,
                seed=7100 + idx,
            )
            compare.run_pipeline_batch(
                readings=cohort,
                ledger=ledger,
                batch_size=4,
                shard_count=3,
            )
        target_batch = batch_ids[0]
        target_puck = f"ZR-{active.version:02d}-00003"
        before_board = ledger.release_board(recipe_version=active.version)
        before_releasable = sum(1 for e in before_board if e.releasable)

        outcome = compare.retract_bad_puck(
            puck_code=target_puck,
            sinter_batch_id=target_batch,
            reason="spectrophotometer_recheck_rejected",
            ledger=ledger,
        )
        replay_outcome = compare.retract_bad_puck(
            puck_code=target_puck,
            sinter_batch_id=target_batch,
            reason="duplicate_recheck_retry",
            ledger=ledger,
        )
        tainted_board = ledger.release_board(recipe_version=active.version)
        review = compare.reconcile_committed_batch(target_batch, ledger)

        recompute = compare.recompute_recipe_version(active.version, ledger)
        final_board = ledger.release_board(recipe_version=active.version)
        final_review = compare.reconcile_committed_batch(target_batch, ledger)
        checkpoint = ledger.get_checkpoint(active.version)
        return {
            "command": "retraction-replay",
            "retraction_applied": outcome.applied,
            "retry_idempotent": (not replay_outcome.applied)
            and replay_outcome.reason == "already_retracted",
            "remaining_valid_count": outcome.remaining_valid_count,
            "adjusted_mean_tp": round(outcome.adjusted_mean_tp, 12),
            "adjusted_digest": outcome.adjusted_digest_sha256,
            "downstream_held_batches": outcome.downstream_held_batches,
            "release_board_before_releasable": before_releasable,
            "release_board_tainted": [
                {"batch": e.sinter_batch_id, "releasable": e.releasable, "status": e.assessment_status}
                for e in tainted_board
            ],
            "review_consistent_before_recompute": review.consistent,
            "recomputed_batches": recompute.recomputed_batches,
            "blocked_batches": list(recompute.blocked_batches),
            "final_release_summary": ledger.get_release_summary(recipe_version=active.version),
            "final_review_consistent": final_review.consistent,
            "final_digest_match": final_review.digest_match,
            "final_step_index": checkpoint.step_index,
            "final_revision": checkpoint.revision,
            "final_release_board": [
                {"batch": e.sinter_batch_id, "releasable": e.releasable, "status": e.assessment_status}
                for e in final_board
            ],
        }
    finally:
        ledger.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zirconia-crown",
        description="Zirconia dental crown microwave sintering alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end sintering demo pipeline")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1000, help="Number of zirconia pucks")
    p_bench.add_argument("--batch-size", type=int, default=32, help="Tray microbatch size")
    p_bench.add_argument("--shards", type=int, default=4, help="Microwave cavity shard count")

    p_replay = sub.add_parser("fault-replay", help="Replay parity, quarantine, and rollback faults")
    p_replay.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    p_retract = sub.add_parser(
        "retraction-replay",
        help="Replay online bad-puck withdrawal, release board, and recompute",
    )
    p_retract.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP API server")
    p_serve.add_argument("--host", default=os.environ.get("ZIRCONIA_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("ZIRCONIA_PORT", "18610")))
    p_serve.add_argument("--db-path", default=os.environ.get("ZIRCONIA_DB_PATH", ":memory:"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "demo":
        print(json.dumps(run_demo(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        print(
            json.dumps(
                run_bench(items=args.items, batch_size=args.batch_size, shard_count=args.shards),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "retraction-replay":
        print(json.dumps(run_retraction_replay(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "serve":
        server, app = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            app.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())

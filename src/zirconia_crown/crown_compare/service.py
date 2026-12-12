"""Service facade for five-mode parity reconciliation, fault replay, and benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from zirconia_crown.cavity_reducer.contracts import CavityReductionReport
from zirconia_crown.cavity_reducer.service import CavityReducerService
from zirconia_crown.dental_ledger.contracts import DensifyCheckpoint, RecipeVersion
from zirconia_crown.dental_ledger.service import DentalLedgerService
from zirconia_crown.microwave_step.service import MicrowaveStepService
from zirconia_crown.puck_collector.contracts import PuckReading
from zirconia_crown.puck_collector.service import PuckCollectorService
from zirconia_crown.shade_aligner.service import ShadeAlignerService
from zirconia_crown.transluc_gate.contracts import GateVerdict
from zirconia_crown.transluc_gate.service import TranslucGateService

from .contracts import (
    BenchmarkReport,
    FaultReplayReport,
    FiveModeParityReport,
    ModeSummary,
)


class CrownCompareService:
    """Orchestrates end-to-end reconciliation, five-mode parity checks, and benchmarks."""

    def __init__(self) -> None:
        self._collector = PuckCollectorService()
        self._aligner = ShadeAlignerService()
        self._reducer = CavityReducerService()
        self._stepper = MicrowaveStepService()
        self._gate = TranslucGateService(stepper=self._stepper)

    def generate_synthetic_cohort(
        self,
        count: int = 24,
        sinter_batch_id: str = "SINTER-2026-001",
        recipe_version: int = 1,
        base_tp: float = 16.5,
        seed: int = 1711,
    ) -> list[PuckReading]:
        """Generate a reproducible batch of zirconia dental crown puck observations."""
        rng = random.Random(seed)
        pucks: list[PuckReading] = []
        base_ts = 1_760_000_000
        for idx in range(count):
            yttria = round(3.0 + rng.uniform(0.0, 2.2), 4)
            density = round(3.06 + rng.uniform(0.0, 0.22), 4)
            power = round(2.1 + rng.uniform(0.0, 1.4), 4)
            temp = round(1518.0 + rng.uniform(-3.0, 3.0), 3)
            tp = round(base_tp + rng.uniform(-0.35, 0.35), 4)
            pucks.append(
                PuckReading(
                    puck_code=f"ZR-{recipe_version:02d}-{idx:05d}",
                    sinter_batch_id=sinter_batch_id,
                    recipe_version=recipe_version,
                    cavity_slot=idx % 12,
                    soak_ts_s=base_ts + idx * 15,
                    yttria_mol_pct=yttria,
                    green_density=density,
                    mw_power_kw=power,
                    soak_temp_c=temp,
                    translucency_tp=tp,
                    is_pad=False,
                )
            )
        return pucks

    def run_pipeline_batch(
        self,
        readings: Sequence[PuckReading],
        ledger: DentalLedgerService,
        batch_size: int = 8,
        shard_count: int = 3,
        pad_to_batch_size: bool = True,
    ) -> tuple[CavityReductionReport, GateVerdict]:
        """Execute full intake -> align -> reduce -> gate -> WAL commit pipeline."""
        plan = self._collector.build_collection_plan(
            readings=readings,
            batch_size=batch_size,
            shard_count=shard_count,
            pad_to_batch_size=pad_to_batch_size,
        )
        reduction = self._reducer.reduce_from_plan(plan, aligner=self._aligner)
        verdict = self._gate.evaluate_and_commit(reduction, ledger=ledger)
        return reduction, verdict

    def _run_mode(
        self,
        mode_name: str,
        readings: Sequence[PuckReading],
        recipe: RecipeVersion,
        checkpoint: DensifyCheckpoint,
        batch_size: int,
        shard_count: int,
        pad: bool,
    ) -> ModeSummary:
        plan = self._collector.build_collection_plan(
            readings=readings,
            batch_size=batch_size,
            shard_count=shard_count,
            pad_to_batch_size=pad,
            poison_value=9999.0,
        )
        reduction = self._reducer.reduce_from_plan(plan, aligner=self._aligner)
        step = self._stepper.preview_step_update(
            reduction=reduction, recipe=recipe, checkpoint=checkpoint
        )
        return ModeSummary(
            mode_name=mode_name,
            valid_count=reduction.valid_count,
            mean_tp=reduction.mean_tp,
            var_tp=reduction.var_tp,
            weighted_score=reduction.weighted_score,
            new_densify_weight=step.new_densify_weight,
            new_power_bias=step.new_power_bias,
            digest_sha256=reduction.digest_sha256,
        )

    def run_five_mode_parity(
        self,
        readings: Sequence[PuckReading],
        recipe: RecipeVersion,
        checkpoint: DensifyCheckpoint,
        micro_batch_size: int = 4,
        shard_count: int = 3,
    ) -> FiveModeParityReport:
        """Compare single, microbatch, full-batch, shuffled, and padded multi-shard modes."""
        shuffled = list(readings)
        random.Random(202611).shuffle(shuffled)
        full_size = max(1, len(readings))
        modes = (
            self._run_mode("single", readings, recipe, checkpoint, 1, 1, False),
            self._run_mode("microbatch", readings, recipe, checkpoint, micro_batch_size, 1, False),
            self._run_mode("full_batch", readings, recipe, checkpoint, full_size, 1, False),
            self._run_mode("shuffled", shuffled, recipe, checkpoint, micro_batch_size, 1, False),
            self._run_mode(
                "padded_sharded", readings, recipe, checkpoint, micro_batch_size, shard_count, True
            ),
        )
        ref = modes[0]
        max_mean_diff = max(abs(m.mean_tp - ref.mean_tp) for m in modes)
        max_var_diff = max(abs(m.var_tp - ref.var_tp) for m in modes)
        max_weight_diff = max(abs(m.new_densify_weight - ref.new_densify_weight) for m in modes)
        digests_match = all(m.digest_sha256 == ref.digest_sha256 for m in modes)
        all_aligned = (
            digests_match
            and max_mean_diff <= 1e-12
            and max_var_diff <= 1e-12
            and max_weight_diff <= 1e-12
        )
        batch_id = readings[0].sinter_batch_id if readings else ""
        return FiveModeParityReport(
            sinter_batch_id=batch_id,
            recipe_version=recipe.version,
            all_aligned=all_aligned,
            max_mean_diff=max_mean_diff,
            max_var_diff=max_var_diff,
            max_weight_diff=max_weight_diff,
            reference_digest=ref.digest_sha256,
            modes=modes,
        )

    def run_benchmark(
        self,
        items: int = 1000,
        batch_size: int = 32,
        shard_count: int = 4,
    ) -> BenchmarkReport:
        """Measure O(N) streaming throughput, P95 microbatch latency, and peak memory KB."""
        readings = self.generate_synthetic_cohort(
            count=items,
            sinter_batch_id=f"BENCH-{items}",
            recipe_version=1,
            seed=1711 + items,
        )
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        plan = self._collector.build_collection_plan(
            readings=readings,
            batch_size=batch_size,
            shard_count=shard_count,
            pad_to_batch_size=True,
        )
        profile = self._aligner.fit_profile(plan)
        batch_latencies_ms: list[float] = []
        aligned_all = []
        for mb in plan.microbatches:
            b0 = time.perf_counter()
            aligned_all.append(self._aligner.align_microbatch(mb, profile))
            batch_latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        reduction = self._reducer.reduce_microbatches(aligned_all)
        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        batch_latencies_ms.sort()
        p95_idx = min(len(batch_latencies_ms) - 1, max(0, math.ceil(0.95 * len(batch_latencies_ms)) - 1))
        p95_ms = batch_latencies_ms[p95_idx] if batch_latencies_ms else 0.0
        return BenchmarkReport(
            items=items,
            batch_size=batch_size,
            shard_count=shard_count,
            elapsed_ms=round(elapsed_s * 1000.0, 3),
            throughput_items_per_sec=round(items / elapsed_s, 2),
            p95_batch_ms=round(p95_ms, 4),
            peak_memory_kb=round(peak_bytes / 1024.0, 2),
            digest_sha256=reduction.digest_sha256,
        )

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Replay five-mode parity, micro-crack shard quarantine, and rollback version isolation."""
        ledger = DentalLedgerService(db_path=db_path)
        try:
            active_v1 = ledger.get_active_version()
            cp_v1 = ledger.get_checkpoint(active_v1.version)
            clean_cohort = self.generate_synthetic_cohort(
                count=23, sinter_batch_id="REPLAY-PARITY-01", recipe_version=1
            )
            parity = self.run_five_mode_parity(clean_cohort, active_v1, cp_v1)

            cracked_cohort = list(
                self.generate_synthetic_cohort(
                    count=18, sinter_batch_id="REPLAY-CRACK-02", recipe_version=1, seed=42
                )
            )
            plan_crack = self._collector.build_collection_plan(
                cracked_cohort, batch_size=6, shard_count=3, pad_to_batch_size=True
            )
            mutated_pucks: list[PuckReading] = []
            for mb in plan_crack.microbatches:
                for p in mb.pucks:
                    if p.is_pad:
                        continue
                    if mb.shard_id == 2:
                        mutated_pucks.append(
                            PuckReading(
                                puck_code=p.puck_code,
                                sinter_batch_id=p.sinter_batch_id,
                                recipe_version=p.recipe_version,
                                cavity_slot=p.cavity_slot,
                                soak_ts_s=p.soak_ts_s,
                                yttria_mol_pct=p.yttria_mol_pct,
                                green_density=p.green_density,
                                mw_power_kw=p.mw_power_kw,
                                soak_temp_c=p.soak_temp_c,
                                translucency_tp=12.1,
                                is_pad=False,
                            )
                        )
                    else:
                        mutated_pucks.append(p)
            _, crack_verdict = self.run_pipeline_batch(
                mutated_pucks, ledger=ledger, batch_size=6, shard_count=3
            )

            ledger.register_version(
                version=2,
                name="5Y-PSZ-HighTranslucency-v2",
                target_tp=18.2,
                max_drift_tp=0.80,
                activate=True,
            )
            ledger.rollback_to_version(1)
            stale_v2_pucks = self.generate_synthetic_cohort(
                count=8, sinter_batch_id="REPLAY-STALE-V2", recipe_version=2, base_tp=18.2
            )
            _, stale_verdict = self.run_pipeline_batch(
                stale_v2_pucks, ledger=ledger, batch_size=4, shard_count=2
            )
            return FaultReplayReport(
                five_mode_parity=parity,
                quarantine_triggered=len(crack_verdict.quarantined_shard_ids) > 0,
                quarantined_shards=crack_verdict.quarantined_shard_ids,
                stale_version_rejected=(
                    not stale_verdict.accepted
                    and stale_verdict.status == "rejected_stale_version"
                ),
                active_version_after_rollback=ledger.get_active_version().version,
            )
        finally:
            ledger.close()

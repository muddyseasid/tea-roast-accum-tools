from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from tea_roast_accum.cli import run_cli
from tea_roast_accum.drum_batch_merge import float_to_micro, reduce_scaled_samples
from tea_roast_accum.http_api import TeaHttpRouter, create_server
from tea_roast_accum.leaf_trough_intake import LeafDrumSample, ingest_trough_batch
from tea_roast_accum.lot_release import (
    build_narrative_scenario,
    evaluate_lot_release,
    plan_packing,
)
from tea_roast_accum.lot_release.types import LotReleaseAssessment
from tea_roast_accum.orchestrator import TeaRoastOrchestrator
from tea_roast_accum.overferm_drift_gate.api import evaluate_overferm_gate
from tea_roast_accum.polyphenol_scaler.api import fit_polyphenol_profile, scale_leaf_records
from tea_roast_accum.roll_press_accum.api import accumulate_micro_states
from tea_roast_accum.tea_epoch_ledger import RuleEpochConfig

BASE_TS = 1_710_000_000_000
WM = BASE_TS + 120_000


def epoch_config(drift_threshold: float = 1.85, rule_epoch: int = 1) -> RuleEpochConfig:
    return RuleEpochConfig(
        rule_epoch=rule_epoch,
        recipe_name="lot-release-test",
        variance_floor=1e-9,
        scale_clip=8.0,
        grad_clip_norm=2.5,
        decay_rate=0.95,
        drift_threshold=drift_threshold,
        weight_temp=1.0,
        created_at_ms=1000,
    )


def dew_samples(n: int = 16, seed: int = 3) -> list[LeafDrumSample]:
    """Morning-dew lot: strong heat/oxidation/gradient -> whole-lot degree over threshold."""
    import random

    rng = random.Random(seed)
    out: list[LeafDrumSample] = []
    for i in range(n):
        out.append(
            LeafDrumSample(
                harvest_lot="LOT-MORNING-DEW",
                drum_id="DRUM-01",
                ts_ms=BASE_TS + i * 1000,
                ox_index=1e8 + i * 0.6 + rng.uniform(-0.3, 0.3),
                moisture_pct=rng.uniform(66.0, 70.0),
                drum_temp_c=rng.uniform(252.0, 272.0),
                press_kpa=rng.uniform(60.0, 74.0),
                grad_ox=rng.uniform(3.2, 4.0),
                grad_press=rng.uniform(2.5, 3.1),
            )
        )
    return out


def sun_samples(n: int = 16, seed: int = 9, ts_offset: int = 30_000) -> list[LeafDrumSample]:
    """Normal noon-sun lot: comfortably within tolerance when processed alone."""
    import random

    rng = random.Random(seed)
    out: list[LeafDrumSample] = []
    for i in range(n):
        out.append(
            LeafDrumSample(
                harvest_lot="LOT-NOON-SUN",
                drum_id="DRUM-01",
                ts_ms=BASE_TS + ts_offset + i * 1000,
                ox_index=1e8 + rng.uniform(-0.4, 0.4),
                moisture_pct=rng.uniform(57.0, 61.0),
                drum_temp_c=rng.uniform(214.0, 222.0),
                press_kpa=rng.uniform(38.0, 46.0),
                grad_ox=rng.uniform(-0.1, 0.3),
                grad_press=rng.uniform(-0.15, 0.25),
            )
        )
    return out


def standalone_lot_degree(samples: list[LeafDrumSample], cfg: RuleEpochConfig | None = None) -> float:
    """Reference oracle: the public whole-lot standalone pipeline."""
    cfg = cfg or epoch_config()
    intake = ingest_trough_batch(samples, watermark_ms=WM)
    records = intake.active_records
    profile = fit_polyphenol_profile(records, cfg)
    scaled = scale_leaf_records(records, profile)
    state = reduce_scaled_samples(scaled, cfg)
    grad = accumulate_micro_states([state], cfg, macro_step=0)
    verdict = evaluate_overferm_gate(state, grad, cfg)
    return verdict.assessments[0].drift_score


class TestLotFermentationEquivalence(unittest.TestCase):
    def test_mixed_drum_each_lot_matches_standalone_whole_batch(self) -> None:
        dew, sun = dew_samples(), sun_samples()
        cfg = epoch_config()
        expected_dew = evaluate_lot_release("LOT-MORNING-DEW", dew, cfg, watermark_ms=WM)
        expected_sun = evaluate_lot_release("LOT-NOON-SUN", sun, cfg, watermark_ms=WM)

        orch = TeaRoastOrchestrator(":memory:")
        try:
            res = orch.submit_batch(
                "mixed-one-request", dew + sun, watermark_ms=WM, micro_batch_size=4,
                available_drums=["DRUM-01", "DRUM-02"],
            )
            by_lot = {item["harvest_lot"]: item for item in res["lot_releases"]}
            self.assertEqual(set(by_lot), {"LOT-MORNING-DEW", "LOT-NOON-SUN"})
            # Degrees are exactly the standalone whole-lot values even though the
            # two lots share DRUM-01 and were scored through one submission.
            self.assertAlmostEqual(
                by_lot["LOT-MORNING-DEW"]["fermentation_degree"],
                expected_dew.fermentation_degree, places=12,
            )
            self.assertAlmostEqual(
                by_lot["LOT-NOON-SUN"]["fermentation_degree"],
                expected_sun.fermentation_degree, places=12,
            )
            # The aberrant dew lot is blocked; the normal noon lot is released.
            self.assertFalse(by_lot["LOT-MORNING-DEW"]["released"])
            self.assertEqual(by_lot["LOT-MORNING-DEW"]["release_status"], "blocked")
            self.assertTrue(by_lot["LOT-NOON-SUN"]["released"])
            self.assertEqual(by_lot["LOT-NOON-SUN"]["release_status"], "released")
            self.assertGreater(by_lot["LOT-MORNING-DEW"]["fermentation_degree"], 1.85)
            self.assertLess(by_lot["LOT-NOON-SUN"]["fermentation_degree"], 1.85)
        finally:
            orch.close()

    def test_split_shuffled_chunks_across_keys_match_whole_lot_exactly(self) -> None:
        import random

        sun = sun_samples()
        reference = standalone_lot_degree(sun)
        rng = random.Random(20261211)
        shuffled = list(sun)
        rng.shuffle(shuffled)
        chunks = [shuffled[i::4] for i in range(4)]

        orch = TeaRoastOrchestrator(":memory:")
        try:
            for idx, chunk in enumerate(chunks):
                res = orch.submit_batch(
                    f"sun-shard-{idx}", chunk, watermark_ms=WM, micro_batch_size=2,
                )
                self.assertIn("LOT-NOON-SUN", res["lot_release_map"])
            view = orch.get_lot_release_view()
            final = next(lot for lot in view["lots"] if lot["harvest_lot"] == "LOT-NOON-SUN")
            self.assertLess(abs(final["fermentation_degree"] - reference), 1e-12)
            self.assertTrue(final["released"])
        finally:
            orch.close()

    def test_chunk_order_does_not_change_final_degree(self) -> None:
        sun = sun_samples(n=20, seed=31)
        orders = (
            sun,
            list(reversed(sun)),
            [sun[i] for i in (list(range(0, 20, 2)) + list(range(1, 20, 2)))],
        )
        degrees: list[float] = []
        for order_idx, ordered in enumerate(orders):
            orch = TeaRoastOrchestrator(":memory:")
            try:
                rng_order = [ordered[i] for i in sorted(range(len(ordered)), key=lambda i: (i * 7) % len(ordered))]
                for chunk_idx, chunk in enumerate([rng_order[i::3] for i in range(3)]):
                    orch.submit_batch(f"order-{order_idx}-shard-{chunk_idx}", chunk, watermark_ms=WM)
                view = orch.get_lot_release_view()
                degrees.append(next(l["fermentation_degree"] for l in view["lots"] if l["harvest_lot"] == "LOT-NOON-SUN"))
            finally:
                orch.close()
        self.assertAlmostEqual(degrees[0], degrees[1], places=12)
        self.assertAlmostEqual(degrees[0], degrees[2], places=12)

    def test_empty_trough_purge_sentinel_and_late_samples_are_not_counted(self) -> None:
        clean = sun_samples(n=12, seed=71)
        clean_degree = standalone_lot_degree(clean)
        polluted = clean + [
            LeafDrumSample("LOT-NOON-SUN", "DRUM-01", BASE_TS + 50_000, 1e8 + 999.0, 60.0, 290.0, 80.0, 50.0, -40.0,
                           purge_cycle=True),
            LeafDrumSample("LOT-NOON-SUN", "DRUM-01", BASE_TS + 51_000, -9999.0, 60.0, 215.0, 40.0, 10.0, 10.0),
            LeafDrumSample("LOT-NOON-SUN", "DRUM-02", BASE_TS + 52_000, 1e8 + 12.0, 59.0, 218.0, 42.0, 0.2, 0.1,
                           empty_trough=True),
            LeafDrumSample("LOT-NOON-SUN", "DRUM-01", WM + 60_000, 1e8 + 500.0, 30.0, 280.0, 90.0, 9.0, 9.0),
        ]
        orch = TeaRoastOrchestrator(":memory:")
        try:
            res = orch.submit_batch("masked-late-batch", polluted, watermark_ms=WM, micro_batch_size=4)
            summary = res["intake"]
            self.assertEqual(summary["active_count"], 12)
            self.assertEqual(summary["masked_count"], 3)
            self.assertEqual(summary["future_quarantined_count"], 1)
            lot = res["lot_release_map"]["LOT-NOON-SUN"]
            self.assertEqual(lot["active_count"], 12)
            self.assertEqual(lot["masked_count"], 3)
            self.assertEqual(lot["future_count"], 1)
            self.assertAlmostEqual(lot["fermentation_degree"], clean_degree, places=12)
        finally:
            orch.close()


class TestReleaseGatesRolling(unittest.TestCase):
    def test_only_released_lots_feed_rolling_accumulator(self) -> None:
        dew, sun = dew_samples(), sun_samples()
        expected_sun_grad_ox = sum(float_to_micro(s.grad_ox) for s in sun)
        expected_sun_grad_pr = sum(float_to_micro(s.grad_press) for s in sun)

        orch = TeaRoastOrchestrator(":memory:")
        try:
            res = orch.submit_batch("gate-rolling", dew + sun, watermark_ms=WM, micro_batch_size=4)
            gate = res["rolling_gate"]
            self.assertEqual(gate["included_lots"], ["LOT-NOON-SUN"])
            self.assertEqual(gate["excluded_lots"], ["LOT-MORNING-DEW"])
            self.assertEqual(gate["grad_step"]["active_samples"], len(sun))
            # The response grad step must describe only the released lot.
            self.assertAlmostEqual(
                gate["grad_step"]["raw_grad_ox"],
                expected_sun_grad_ox / 1e8, places=8,
            )
            slot = orch._bank.snapshot_all_slots()[1]
            self.assertEqual(slot["active_samples"], len(sun))
            self.assertEqual(slot["grad_ox_micro"], expected_sun_grad_ox)
            self.assertEqual(slot["grad_press_micro"], expected_sun_grad_pr)
            audit = orch.get_audit_view()
            audit_lots = {lot["harvest_lot"]: lot["released"] for lot in audit["lot_releases"]}
            self.assertEqual(audit_lots, {"LOT-MORNING-DEW": False, "LOT-NOON-SUN": True})
        finally:
            orch.close()


class TestRestartAndConcurrentRetry(unittest.TestCase):
    def test_restart_then_concurrent_retries_return_identical_release(self) -> None:
        samples, wm = build_narrative_scenario()
        payload = {
            "batch_key": "restart-narr-01",
            "watermark_ms": wm,
            "micro_batch_size": 4,
            "available_drums": ["DRUM-01", "DRUM-02"],
            "samples": [s.to_dict() for s in samples],
        }
        body = json.dumps(payload).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "tea-ledger.db")
            orch1 = TeaRoastOrchestrator(db_path)
            first = orch1.submit_batch(
                "restart-narr-01", samples, watermark_ms=wm, micro_batch_size=4,
                available_drums=["DRUM-01", "DRUM-02"],
            )
            first_map = json.dumps(first["lot_release_map"], sort_keys=True, ensure_ascii=False)
            first_plan = json.dumps(first["packing_plan"], sort_keys=True, ensure_ascii=False)
            orch1.close()

            orch2 = TeaRoastOrchestrator(db_path)
            router = TeaHttpRouter(orch2)

            def retry(_: int):
                return router.dispatch("POST", "/api/v1/tea/batches", body)

            with ThreadPoolExecutor(max_workers=8) as pool:
                outcomes = list(pool.map(retry, range(16)))
            statuses = {status for status, _ in outcomes}
            self.assertEqual(statuses, {200})
            self.assertTrue(all(res["idempotent_replay"] for _, res in outcomes))
            maps = {json.dumps(res["lot_release_map"], sort_keys=True, ensure_ascii=False) for _, res in outcomes}
            plans = {json.dumps(res["packing_plan"], sort_keys=True, ensure_ascii=False) for _, res in outcomes}
            self.assertEqual(len(maps), 1)
            self.assertEqual(len(plans), 1)
            self.assertEqual(next(iter(maps)), first_map)
            self.assertEqual(next(iter(plans)), first_plan)
            self.assertEqual(
                len([c for c in orch2.ledger.list_commits(limit=50) if c.batch_key == "restart-narr-01"]),
                1,
            )

            # The durable lot union keeps working after restart: append a new shard
            # of the normal lot and compare against the standalone extended lot.
            narrative_sun = [
                s for s in samples
                if s.harvest_lot == "LOT-NOON-SUN"
                and not s.purge_cycle and not s.empty_trough
                and s.ox_index != -9999.0 and s.ts_ms <= wm
            ]
            self.assertEqual(len(narrative_sun), 16)
            extra = sun_samples(n=4, seed=99, ts_offset=46_000)
            extended_reference = evaluate_lot_release(
                "LOT-NOON-SUN", narrative_sun + extra, epoch_config(), watermark_ms=wm,
            )
            orch2.submit_batch("after-restart-sun-shard", extra, watermark_ms=wm)
            view = orch2.get_lot_release_view()
            final_degree = next(
                lot["fermentation_degree"] for lot in view["lots"] if lot["harvest_lot"] == "LOT-NOON-SUN"
            )
            self.assertAlmostEqual(final_degree, extended_reference.fermentation_degree, places=12)
            orch2.close()

    def test_concurrent_first_submission_applies_once(self) -> None:
        samples = sun_samples(n=24, seed=123)
        wm = WM
        orch = TeaRoastOrchestrator(":memory:")
        try:
            with ThreadPoolExecutor(max_workers=12) as pool:
                outcomes = list(pool.map(
                    lambda _: orch.submit_batch("concurrent-first-key", samples, watermark_ms=wm),
                    range(24),
                ))
            self.assertEqual(sum(1 for r in outcomes if not r["idempotent_replay"]), 1)
            self.assertEqual(sum(1 for r in outcomes if r["idempotent_replay"]), 23)
            digests = {r["merged"]["numeric_digest"] for r in outcomes if "merged" in r}
            self.assertEqual(len(digests), 1)
            self.assertEqual(len(orch.ledger.list_commits(limit=10)), 1)
        finally:
            orch.close()

    def test_http_server_concurrent_retry_over_real_socket(self) -> None:
        samples, wm = build_narrative_scenario()
        body = json.dumps({
            "batch_key": "http-concurrent-key", "watermark_ms": wm,
            "samples": [s.to_dict() for s in samples],
        }).encode("utf-8")
        orch = TeaRoastOrchestrator(":memory:")
        server = create_server("127.0.0.1", 0, orch)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]

            def post(_: int):
                req = Request(
                    f"http://127.0.0.1:{port}/api/v1/tea/batches",
                    data=body, headers={"Content-Type": "application/json"}, method="POST",
                )
                with urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            with ThreadPoolExecutor(max_workers=12) as pool:
                outcomes = list(pool.map(post, range(24)))
            self.assertTrue(all(status == 200 for status, _ in outcomes))
            # Exactly one request computes the commit; every other concurrent
            # retry replays the persisted envelope (winner may be any index).
            self.assertEqual(sum(1 for _, res in outcomes if not res["idempotent_replay"]), 1)
            self.assertEqual(sum(1 for _, res in outcomes if res["idempotent_replay"]), 23)
            release_sets = {
                json.dumps({l["harvest_lot"]: l["released"] for l in res["lot_releases"]}, sort_keys=True)
                for _, res in outcomes
            }
            self.assertEqual(release_sets, {'{"LOT-MORNING-DEW": false, "LOT-NOON-SUN": true}'})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            orch.close()


class TestPackingPlan(unittest.TestCase):
    def _watch_assessment(self, lot: str = "LOT-WATCH") -> LotReleaseAssessment:
        return LotReleaseAssessment(
            rule_epoch=1, harvest_lot=lot, active_count=10, masked_count=0, future_count=0,
            threshold=1.85, fermentation_degree=1.5, ferm_energy_mean=0.2, ferm_energy_std=0.4,
            mean_grad_mag=0.3, drift_score=1.5, gate_status="watch", release_status="watch",
            released=True, reason="drift_watch_band", drum_ids=("DRUM-01",),
            quarantined_drums=(), drum_assessments=(), numeric_digest="x", evaluated_at_ms=1,
        )

    def test_auto_mixed_when_all_healthy_and_drums_scarce(self) -> None:
        sun_a = evaluate_lot_release("LOT-A", sun_samples(n=12, seed=1), epoch_config(), watermark_ms=WM)
        sun_b = evaluate_lot_release("LOT-B", sun_samples(n=12, seed=2, ts_offset=40_000), epoch_config(), watermark_ms=WM)
        plan = plan_packing([sun_a, sun_b], policy="auto", available_drums=1)
        self.assertEqual(plan.resolved_mode, "mixed")
        self.assertEqual(plan.drums_used, 1)
        self.assertEqual(plan.drums_required_mixed, 1)
        self.assertEqual(plan.drums_required_separate, 2)
        self.assertIn("drum_shortage_forces_mixed", plan.reason_codes)
        self.assertTrue(plan.explanation)
        self.assertIn("滚筒", plan.explanation)

    def test_auto_separate_when_risk_present_and_drums_available(self) -> None:
        healthy = evaluate_lot_release("LOT-HEALTHY", sun_samples(n=12, seed=5), epoch_config(), watermark_ms=WM)
        watch = self._watch_assessment()
        plan = plan_packing([healthy, watch], policy="auto", available_drums=["DRUM-01", "DRUM-02"])
        self.assertEqual(plan.resolved_mode, "separate")
        self.assertEqual(plan.drums_used, 2)
        self.assertIn("risk_isolation_separate", plan.reason_codes)
        drums = {a.harvest_lot: a.drum_id for a in plan.assignments if a.released}
        self.assertNotEqual(drums["LOT-HEALTHY"], drums["LOT-WATCH"])
        self.assertIn("分炒", plan.explanation)
        self.assertEqual(plan.tradeoff["separate"]["drums_required"], 2)

    def test_explicit_mixed_and_separate_policies_and_shortage_fallback(self) -> None:
        a = evaluate_lot_release("LOT-A", sun_samples(n=8, seed=1), epoch_config(), watermark_ms=WM)
        b = evaluate_lot_release("LOT-B", sun_samples(n=8, seed=2), epoch_config(), watermark_ms=WM)
        forced_mixed = plan_packing([a, b], policy="mixed", available_drums=2)
        self.assertEqual(forced_mixed.resolved_mode, "mixed")
        self.assertEqual(forced_mixed.drums_used, 1)

        forced_sep = plan_packing([a, b], policy="separate", available_drums=2)
        self.assertEqual(forced_sep.resolved_mode, "separate")
        self.assertEqual(forced_sep.drums_used, 2)

        fallback = plan_packing([a, b], policy="separate", available_drums=1)
        self.assertEqual(fallback.resolved_mode, "mixed")
        self.assertIn("insufficient_drums_separate_fallback_mixed", fallback.reason_codes)

    def test_blocked_lot_is_held_without_rolling_assignment(self) -> None:
        dew = evaluate_lot_release("LOT-DEW", dew_samples(), epoch_config(), watermark_ms=WM)
        sun = evaluate_lot_release("LOT-SUN", sun_samples(), epoch_config(), watermark_ms=WM)
        plan = plan_packing([dew, sun], policy="auto", available_drums=4)
        by_lot = {a.harvest_lot: a for a in plan.assignments}
        self.assertFalse(by_lot["LOT-DEW"].released)
        self.assertIsNone(by_lot["LOT-DEW"].drum_id)
        self.assertEqual(by_lot["LOT-DEW"].action, "hold_for_rework")
        self.assertTrue(by_lot["LOT-SUN"].released)
        self.assertEqual(by_lot["LOT-SUN"].action, "release_to_rolling")


class TestLotHttpContractAndCli(unittest.TestCase):
    def test_lots_route_registered_and_queryable(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            router = TeaHttpRouter(orch)
            paths = {r["path"] for r in router.dispatch("GET", "/routes")[1]["routes"]}
            self.assertIn("/api/v1/tea/lots", paths)
            samples, wm = build_narrative_scenario()
            body = json.dumps({
                "batch_key": "http-contract", "watermark_ms": wm,
                "available_drums": ["DRUM-01", "DRUM-02"],
                "samples": [s.to_dict() for s in samples],
            }).encode("utf-8")
            status, res = router.dispatch("POST", "/api/v1/tea/batches", body)
            self.assertEqual(status, 200)
            self.assertIn("lot_releases", res)
            self.assertIn("packing_plan", res)
            self.assertIn("release_summary", res)
            for lot in res["lot_releases"]:
                for key in ("harvest_lot", "fermentation_degree", "released", "release_status", "reason"):
                    self.assertIn(key, lot)
            self.assertTrue(res["packing_plan"]["explanation"])
            status_lots, view = router.dispatch("GET", "/api/v1/tea/lots")
            self.assertEqual(status_lots, 200)
            self.assertEqual(len(view["lots"]), 2)
            self.assertIsNotNone(view["packing_plan"])
            status_audit, audit = router.dispatch("GET", "/api/v1/tea/audit")
            self.assertEqual(status_audit, 200)
            self.assertEqual(len(audit["lot_releases"]), 2)
        finally:
            orch.close()

    def test_lot_demo_cli_passes_equivalence(self) -> None:
        code, payload = run_cli(["lot-demo"], emit_stdout=False)
        self.assertEqual(code, 0, msg=json.dumps(payload, ensure_ascii=False)[:2000])
        self.assertTrue(payload["split_order_equivalence"]["passed"])
        self.assertEqual(payload["split_order_equivalence"]["max_abs_delta"], 0.0)
        summary = payload["mixed_submission"]["release_summary"]
        self.assertIn("LOT-NOON-SUN", summary["released_lots"])
        self.assertIn("LOT-MORNING-DEW", summary["blocked_lots"])


class TestLotPipelinePerformanceBound(unittest.TestCase):
    def test_mixed_lot_pipeline_is_linear_and_bounded(self) -> None:
        import time
        import tracemalloc

        orch = TeaRoastOrchestrator(":memory:")
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            total = 0
            for batch_idx in range(6):
                samples = sun_samples(n=50, seed=100 + batch_idx) + dew_samples(n=20, seed=200 + batch_idx)
                orch.submit_batch(
                    f"perf-lot-{batch_idx}", samples, watermark_ms=WM + batch_idx * 1000,
                    micro_batch_size=8, available_drums=["DRUM-01", "DRUM-02", "DRUM-03"],
                )
                total += len(samples)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            # Generous absolute guards against accidental quadratic reprocessing or
            # unbounded retention at this scale; the real CLI bench stays unchanged.
            self.assertLess(elapsed_ms, 10_000.0)
            self.assertLess(peak, 20_000_000)
            self.assertLess(peak / total, 20_000.0)
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main()

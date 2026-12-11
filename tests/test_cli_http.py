from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from tea_roast_accum.cli import run_cli
from tea_roast_accum.http_api import TeaHttpRouter, create_server
from tea_roast_accum.orchestrator import TeaRoastOrchestrator
from tea_roast_accum.roast_equiv_probe import generate_synthetic_tea_samples


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_and_bench_and_fault_replay(self) -> None:
        code_demo, demo_out = run_cli(["demo"], emit_stdout=False)
        self.assertEqual(code_demo, 0)
        self.assertTrue(demo_out["parity_passed"])
        self.assertLessEqual(demo_out["parity_max_abs_delta"], 1e-12)

        code_bench, bench_out = run_cli(
            ["bench", "--items", "60", "--batches", "4"], emit_stdout=False
        )
        self.assertEqual(code_bench, 0)
        self.assertEqual(bench_out["items_total"], 60)
        self.assertGreater(bench_out["peak_memory_bytes"], 0)

        code_fault, fault_out = run_cli(["fault-replay"], emit_stdout=False)
        self.assertEqual(code_fault, 0)
        self.assertTrue(fault_out["parity_passed"])
        self.assertTrue(fault_out["idempotent_replay_verified"])
        self.assertTrue(fault_out["late_retraction_applied"])
        self.assertTrue(fault_out["optimistic_lock_conflict_caught"])

    def test_http_healthz_routes_and_not_found(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            router = TeaHttpRouter(orch)
            st_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(body_h["active_epoch"], 1)

            st_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/tea/batches", paths)
            self.assertIn("/api/v1/tea/ledger", paths)
            self.assertIn("/api/v1/tea/audit", paths)
            self.assertIn("/api/v1/tea/rollback", paths)

            st_404, body_404 = router.dispatch("GET", "/api/v1/tea/unknown")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error"], "not_found")
        finally:
            orch.close()

    def test_http_submit_batch_idempotent_replay_and_audit(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            router = TeaHttpRouter(orch)
            samples, wm = generate_synthetic_tea_samples(count=16, seed=77)
            req = json.dumps(
                {
                    "batch_key": "http-b01",
                    "watermark_ms": wm,
                    "micro_batch_size": 4,
                    "samples": [s.to_dict() for s in samples],
                }
            ).encode("utf-8")

            st1, res1 = router.dispatch("POST", "/api/v1/tea/batches", req)
            self.assertEqual(st1, 200)
            self.assertFalse(res1["idempotent_replay"])
            self.assertIn("verdict", res1)

            st2, res2 = router.dispatch("POST", "/api/v1/tea/batches", req)
            self.assertEqual(st2, 200)
            self.assertTrue(res2["idempotent_replay"])
            self.assertEqual(res2["merged_digest"], res1["merged"]["numeric_digest"])

            st_audit, audit = router.dispatch("GET", "/api/v1/tea/audit")
            self.assertEqual(st_audit, 200)
            self.assertEqual(audit["active_epoch"], 1)
            self.assertGreater(audit["future_quarantined_total"], 0)
        finally:
            orch.close()

    def test_http_ledger_and_rollback_with_optimistic_lock_conflict(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            orch.register_new_epoch(expected_epoch=1, recipe_name="autumn-v2", drift_threshold=1.5)
            router = TeaHttpRouter(orch)

            st_led, led = router.dispatch("GET", "/api/v1/tea/ledger?limit=5")
            self.assertEqual(st_led, 200)
            self.assertEqual(led["active_epoch"]["rule_epoch"], 2)

            bad_rb = json.dumps(
                {"expected_epoch": 1, "target_epoch": 1, "reason": "stale"}
            ).encode("utf-8")
            st_409, conflict = router.dispatch("POST", "/api/v1/tea/rollback", bad_rb)
            self.assertEqual(st_409, 409)
            self.assertEqual(conflict["error"], "epoch_conflict")

            good_rb = json.dumps(
                {"expected_epoch": 2, "target_epoch": 1, "reason": "recover"}
            ).encode("utf-8")
            st_ok, rb_out = router.dispatch("POST", "/api/v1/tea/rollback", good_rb)
            self.assertEqual(st_ok, 200)
            self.assertEqual(rb_out["active_epoch"], 1)
            self.assertEqual(rb_out["isolated_epochs"], [2])
        finally:
            orch.close()

    def test_http_validation_and_malformed_json_errors(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            router = TeaHttpRouter(orch)
            st_400, err_json = router.dispatch("POST", "/api/v1/tea/batches", b"{bad-json")
            self.assertEqual(st_400, 400)
            self.assertEqual(err_json["error"], "invalid_json")

            st_422, err_val = router.dispatch(
                "POST", "/api/v1/tea/batches", json.dumps({"batch_key": ""}).encode("utf-8")
            )
            self.assertEqual(st_422, 422)
            self.assertEqual(err_val["error"], "validation_error")
        finally:
            orch.close()

    def test_cross_module_epoch_propagation_on_switch(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        try:
            samples, wm = generate_synthetic_tea_samples(count=12, seed=88)
            r1 = orch.submit_batch("ep1-b1", samples, watermark_ms=wm)
            self.assertEqual(r1["rule_epoch"], 1)
            self.assertEqual(r1["verdict"]["rule_epoch"], 1)

            orch.register_new_epoch(
                expected_epoch=1,
                recipe_name="strict-v2",
                drift_threshold=0.9,
                grad_clip_norm=0.5,
            )
            r2 = orch.submit_batch("ep2-b1", samples, watermark_ms=wm)
            self.assertEqual(r2["rule_epoch"], 2)
            self.assertEqual(r2["merged"]["rule_epoch"], 2)
            self.assertEqual(r2["grad_step"]["rule_epoch"], 2)
            self.assertEqual(r2["verdict"]["rule_epoch"], 2)
            self.assertLessEqual(r2["grad_step"]["clipped_norm"], 0.5 + 1e-12)
        finally:
            orch.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        orch = TeaRoastOrchestrator(":memory:")
        server = create_server("127.0.0.1", 0, orch)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            port = server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            orch.close()


if __name__ == "__main__":
    unittest.main()

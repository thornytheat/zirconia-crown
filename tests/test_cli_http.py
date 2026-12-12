"""Unit tests for CLI commands and standard-library HTTP API endpoints."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from zirconia_crown import cli
from zirconia_crown.http_api import ZirconiaApiApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertTrue(data["five_mode_aligned"])
        self.assertEqual(data["active_version"], 1)
        self.assertEqual(data["quarantine_count"], 0)
        self.assertEqual(len(data["reconcile_digest"]), 64)

    def test_cli_bench_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["bench", "--items", "200", "--batch-size", "16"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["items"], 200)
        self.assertGreater(data["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_aligned"])
        self.assertTrue(data["quarantine_triggered"])
        self.assertTrue(data["stale_version_rejected"])
        self.assertEqual(data["active_version_after_rollback"], 1)

    def test_http_direct_dispatch_batch_and_checkpoint_lifecycle(self) -> None:
        app = ZirconiaApiApp(":memory:")
        try:
            code_h, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code_h, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/pucks/batches", paths)
            self.assertIn("/api/pucks/checkpoints", paths)
            self.assertIn("/api/pucks/versions/rollback", paths)
            self.assertIn("/api/pucks/reconcile", paths)

            payload = {
                "sinter_batch_id": "HTTP-B-01",
                "recipe_version": 1,
                "batch_size": 3,
                "shard_count": 2,
                "pucks": [
                    {"puck_code": f"ZR-HTTP-{i:02d}", "translucency_tp": 16.45 + i * 0.02}
                    for i in range(6)
                ],
            }
            code_b, batch_resp = app.dispatch("POST", "/api/pucks/batches", payload)
            self.assertEqual(code_b, 200)
            self.assertTrue(batch_resp["verdict"]["accepted"])

            code_cp, cp_resp = app.dispatch("GET", "/api/pucks/checkpoints")
            self.assertEqual(code_cp, 200)
            self.assertEqual(cp_resp["committed_batches"], 1)
            self.assertEqual(cp_resp["checkpoint"]["revision"], 1)
        finally:
            app.close()

    def test_http_direct_dispatch_rollback_and_reconcile(self) -> None:
        app = ZirconiaApiApp(":memory:")
        try:
            code_rb, rb_resp = app.dispatch(
                "POST",
                "/api/pucks/versions/rollback",
                {
                    "register_version": {
                        "version": 2,
                        "name": "5Y-PSZ-v2",
                        "target_tp": 18.2,
                        "max_drift_tp": 0.8,
                        "activate": True,
                    },
                    "target_version": 1,
                },
            )
            self.assertEqual(code_rb, 200)
            self.assertEqual(rb_resp["active_version"]["version"], 1)

            code_stale, stale_resp = app.dispatch(
                "POST",
                "/api/pucks/batches",
                {
                    "sinter_batch_id": "HTTP-STALE-V2",
                    "recipe_version": 2,
                    "pucks": [{"puck_code": "ZR-OLD-1", "translucency_tp": 18.2}],
                },
            )
            self.assertEqual(code_stale, 409)
            self.assertEqual(stale_resp["verdict"]["status"], "rejected_stale_version")

            code_rec, rec_resp = app.dispatch("POST", "/api/pucks/reconcile", {"count": 14})
            self.assertEqual(code_rec, 200)
            self.assertTrue(rec_resp["all_aligned"])
        finally:
            app.close()

    def test_http_live_server_smoke_on_ephemeral_port(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/pucks/reconcile",
                data=json.dumps({"count": 12}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                recon = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(recon["all_aligned"])
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()

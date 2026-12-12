"""HTTP-level tests for online retraction, recompute, release board, and review sheet."""

from __future__ import annotations

import unittest

from zirconia_crown.http_api import ZirconiaApiApp


class TestRetractionHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.app = ZirconiaApiApp(":memory:")
        self._commit_batch("HTTP-RTR-A", 8)
        self._commit_batch("HTTP-RTR-B", 8)

    def tearDown(self) -> None:
        self.app.close()

    def _commit_batch(self, batch_id: str, count: int) -> None:
        payload = {
            "sinter_batch_id": batch_id,
            "recipe_version": 1,
            "batch_size": 4,
            "shard_count": 2,
            "pucks": [
                {"puck_code": f"ZR-{batch_id}-{i:02d}", "translucency_tp": 16.45 + (i % 4) * 0.03}
                for i in range(count)
            ],
        }
        code, resp = self.app.dispatch("POST", "/api/pucks/batches", payload)
        self.assertEqual(code, 200, resp)
        self.assertTrue(resp["verdict"]["accepted"])

    def test_routes_manifest_includes_new_endpoints(self) -> None:
        code, resp = self.app.dispatch("GET", "/routes")
        self.assertEqual(code, 200)
        paths = {r["path"] for r in resp["routes"]}
        for path in (
            "/api/pucks/retractions",
            "/api/pucks/recompute",
            "/api/pucks/release-board",
            "/api/pucks/review-sheet",
        ):
            self.assertIn(path, paths)

    def test_retraction_recompute_review_and_board_lifecycle(self) -> None:
        code, board_resp = self.app.dispatch("GET", "/api/pucks/release-board")
        self.assertEqual(code, 200)
        self.assertEqual(board_resp["summary"]["releasable_batches"], 2)

        code, retract_resp = self.app.dispatch(
            "POST",
            "/api/pucks/retractions",
            {
                "puck_code": "ZR-HTTP-RTR-A-02",
                "sinter_batch_id": "HTTP-RTR-A",
                "reason": "spectrophotometer_recheck_rejected",
            },
        )
        self.assertEqual(code, 200, retract_resp)
        self.assertTrue(retract_resp["retraction"]["applied"])
        self.assertEqual(retract_resp["retraction"]["remaining_valid_count"], 7)
        self.assertEqual(retract_resp["retraction"]["downstream_held_batches"], 1)

        # Idempotent retry.
        code, retry_resp = self.app.dispatch(
            "POST",
            "/api/pucks/retractions",
            {
                "puck_code": "ZR-HTTP-RTR-A-02",
                "sinter_batch_id": "HTTP-RTR-A",
                "reason": "retry",
            },
        )
        self.assertEqual(code, 200)
        self.assertFalse(retry_resp["retraction"]["applied"])
        self.assertEqual(retry_resp["retraction"]["reason"], "already_retracted")

        code, board_resp = self.app.dispatch("GET", "/api/pucks/release-board")
        self.assertEqual(code, 200)
        self.assertEqual(board_resp["summary"]["releasable_batches"], 0)
        self.assertEqual(board_resp["summary"]["invalidated_batches"], 2)

        code, review_resp = self.app.dispatch(
            "GET",
            "/api/pucks/review-sheet?sinter_batch_id=HTTP-RTR-A",
        )
        self.assertEqual(code, 200)
        self.assertTrue(review_resp["review_sheet"]["consistent"])
        self.assertTrue(review_resp["review_sheet"]["digest_match"])

        code, recompute_resp = self.app.dispatch(
            "POST", "/api/pucks/recompute", {"recipe_version": 1}
        )
        self.assertEqual(code, 200, recompute_resp)
        self.assertEqual(recompute_resp["report"]["recomputed_batches"], 2)
        self.assertEqual(recompute_resp["release_summary"]["releasable_batches"], 2)

        code, review_resp = self.app.dispatch(
            "GET",
            "/api/pucks/review-sheet?sinter_batch_id=HTTP-RTR-A",
        )
        self.assertEqual(code, 200)
        self.assertTrue(review_resp["review_sheet"]["consistent"])
        self.assertEqual(review_resp["review_sheet"]["assessment_status"], "recomputed")

    def test_retraction_unknown_puck_returns_404(self) -> None:
        code, resp = self.app.dispatch(
            "POST",
            "/api/pucks/retractions",
            {"puck_code": "ZR-GHOST", "sinter_batch_id": "HTTP-RTR-A"},
        )
        self.assertEqual(code, 404)
        self.assertIn("error", resp)

    def test_retraction_missing_fields_returns_400(self) -> None:
        code, resp = self.app.dispatch(
            "POST", "/api/pucks/retractions", {"puck_code": "ZR-X"}
        )
        self.assertEqual(code, 400)

    def test_review_sheet_requires_batch_id(self) -> None:
        code, resp = self.app.dispatch("GET", "/api/pucks/review-sheet")
        self.assertEqual(code, 400)

    def test_new_reporting_unblocked_during_taint(self) -> None:
        self.app.dispatch(
            "POST",
            "/api/pucks/retractions",
            {"puck_code": "ZR-HTTP-RTR-A-01", "sinter_batch_id": "HTTP-RTR-A", "reason": "scrap"},
        )
        self._commit_batch("HTTP-RTR-C", 6)
        code, board_resp = self.app.dispatch("GET", "/api/pucks/release-board")
        self.assertEqual(code, 200)
        statuses = {e["sinter_batch_id"]: e for e in board_resp["entries"]}
        self.assertFalse(statuses["HTTP-RTR-C"]["releasable"])
        self.assertEqual(board_resp["summary"]["total_batches"], 3)


if __name__ == "__main__":
    unittest.main()

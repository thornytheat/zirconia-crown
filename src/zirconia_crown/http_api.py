"""Standard-library HTTP API server for zirconia crown sintering governance."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from zirconia_crown.crown_compare.service import CrownCompareService
from zirconia_crown.dental_ledger.contracts import LedgerError, VersionNotFoundError
from zirconia_crown.dental_ledger.service import DentalLedgerService
from zirconia_crown.puck_collector.contracts import PuckReading

ROUTES_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and ledger health status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route catalog"},
    {"method": "POST", "path": "/api/pucks/batches", "summary": "Align, reduce, gate, and commit a puck batch"},
    {"method": "GET", "path": "/api/pucks/checkpoints", "summary": "Inspect active version checkpoint and quarantines"},
    {"method": "POST", "path": "/api/pucks/versions/rollback", "summary": "Rollback active sintering recipe version"},
    {"method": "POST", "path": "/api/pucks/reconcile", "summary": "Run five-mode batch parity reconciliation"},
)


def _parse_pucks(raw_items: list[dict[str, Any]], default_batch: str, default_version: int) -> list[PuckReading]:
    pucks: list[PuckReading] = []
    for idx, item in enumerate(raw_items):
        pucks.append(
            PuckReading(
                puck_code=str(item["puck_code"]),
                sinter_batch_id=str(item.get("sinter_batch_id", default_batch)),
                recipe_version=int(item.get("recipe_version", default_version)),
                cavity_slot=int(item.get("cavity_slot", idx % 12)),
                soak_ts_s=int(item.get("soak_ts_s", 1_760_000_000 + idx * 10)),
                yttria_mol_pct=float(item.get("yttria_mol_pct", 3.5)),
                green_density=float(item.get("green_density", 3.15)),
                mw_power_kw=float(item.get("mw_power_kw", 2.5)),
                soak_temp_c=float(item.get("soak_temp_c", 1520.0)),
                translucency_tp=float(item["translucency_tp"]),
                is_pad=bool(item.get("is_pad", False)),
            )
        )
    return pucks


class ZirconiaApiApp:
    """Framework-free JSON request dispatcher backed by SQLite WAL ledger."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.ledger = DentalLedgerService(db_path=db_path)
        self.compare = CrownCompareService()

    def close(self) -> None:
        self.ledger.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()
        body = payload or {}

        if verb == "GET" and path == "/healthz":
            active = self.ledger.get_active_version()
            return HTTPStatus.OK, {
                "status": "ok",
                "journal_mode": self.ledger.journal_mode,
                "active_recipe_version": active.version,
                "active_recipe_name": active.name,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTES_MANIFEST)}

        if verb == "GET" and path == "/api/pucks/checkpoints":
            snapshot = self.ledger.export_snapshot()
            return HTTPStatus.OK, {
                "active_version": asdict(snapshot.active_version),
                "checkpoint": asdict(snapshot.checkpoint),
                "committed_batches": snapshot.committed_batches,
                "quarantined_shards": [asdict(q) for q in snapshot.quarantined_shards],
                "retracted_pucks": [asdict(r) for r in snapshot.retracted_pucks],
            }

        if verb == "POST" and path == "/api/pucks/batches":
            return self._handle_submit_batch(body)

        if verb == "POST" and path == "/api/pucks/versions/rollback":
            return self._handle_rollback(body)

        if verb == "POST" and path == "/api/pucks/reconcile":
            return self._handle_reconcile(body)

        return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"}

    def _handle_submit_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_pucks = body.get("pucks")
        if not isinstance(raw_pucks, list) or not raw_pucks:
            return HTTPStatus.BAD_REQUEST, {"error": "field 'pucks' must be a non-empty list"}
        active = self.ledger.get_active_version()
        batch_id = str(body.get("sinter_batch_id", "HTTP-BATCH-001"))
        recipe_ver = int(body.get("recipe_version", active.version))
        batch_size = int(body.get("batch_size", 4))
        shard_count = int(body.get("shard_count", 2))
        try:
            pucks = _parse_pucks(raw_pucks, default_batch=batch_id, default_version=recipe_ver)
            reduction, verdict = self.compare.run_pipeline_batch(
                readings=pucks,
                ledger=self.ledger,
                batch_size=batch_size,
                shard_count=shard_count,
                pad_to_batch_size=True,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid puck payload: {exc}"}
        except LedgerError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        code = HTTPStatus.OK if verdict.accepted else HTTPStatus.CONFLICT
        return code, {
            "verdict": asdict(verdict),
            "reduction": {
                "valid_count": reduction.valid_count,
                "mean_tp": reduction.mean_tp,
                "var_tp": reduction.var_tp,
                "weighted_score": reduction.weighted_score,
                "digest_sha256": reduction.digest_sha256,
            },
        }

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "register_version" in body and isinstance(body["register_version"], dict):
            reg = body["register_version"]
            try:
                self.ledger.register_version(
                    version=int(reg["version"]),
                    name=str(reg.get("name", f"Recipe-v{reg['version']}")),
                    target_tp=float(reg.get("target_tp", 16.5)),
                    max_drift_tp=float(reg.get("max_drift_tp", 0.85)),
                    activate=bool(reg.get("activate", False)),
                )
            except (KeyError, TypeError, ValueError, LedgerError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        if "target_version" not in body:
            return HTTPStatus.BAD_REQUEST, {"error": "field 'target_version' is required"}
        try:
            active = self.ledger.rollback_to_version(int(body["target_version"]))
        except VersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (TypeError, ValueError, LedgerError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        return HTTPStatus.OK, {
            "active_version": asdict(active),
            "versions": [asdict(v) for v in self.ledger.list_versions()],
        }

    def _handle_reconcile(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        active = self.ledger.get_active_version()
        cp = self.ledger.get_checkpoint(active.version)
        raw_pucks = body.get("pucks")
        if raw_pucks is None:
            count = int(body.get("count", 16))
            pucks = self.compare.generate_synthetic_cohort(
                count=count,
                sinter_batch_id=str(body.get("sinter_batch_id", "HTTP-RECON-001")),
                recipe_version=active.version,
                base_tp=active.target_tp,
            )
        elif isinstance(raw_pucks, list) and raw_pucks:
            try:
                pucks = _parse_pucks(
                    raw_pucks,
                    default_batch=str(body.get("sinter_batch_id", "HTTP-RECON-001")),
                    default_version=active.version,
                )
            except (KeyError, TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"invalid puck payload: {exc}"}
        else:
            return HTTPStatus.BAD_REQUEST, {"error": "field 'pucks' must be a non-empty list"}
        report = self.compare.run_five_mode_parity(
            readings=pucks,
            recipe=active,
            checkpoint=cp,
            micro_batch_size=int(body.get("micro_batch_size", 4)),
            shard_count=int(body.get("shard_count", 3)),
        )
        return HTTPStatus.OK, asdict(report)


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18610,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, ZirconiaApiApp]:
    """Create a ThreadingHTTPServer bound to host:port using ZirconiaApiApp."""
    app = ZirconiaApiApp(db_path=db_path)

    class RequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError:
                return None, "invalid Content-Length header"
            if length <= 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, f"malformed JSON body: {exc}"
            if not isinstance(parsed, dict):
                return None, "JSON body must be an object"
            return parsed, None

        def do_GET(self) -> None:  # noqa: N802
            status_code, resp = app.dispatch("GET", self.path)
            self._send_json(status_code, resp)

        def do_POST(self) -> None:  # noqa: N802
            parsed, err = self._read_json_body()
            if err is not None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err})
                return
            status_code, resp = app.dispatch("POST", self.path, parsed)
            self._send_json(status_code, resp)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), RequestHandler)
    return server, app

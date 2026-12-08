"""Local HTTP API that the BattleSense Chrome extension calls.

Endpoints:
    GET  /health      -> {"status": "ok"}
    POST /recommend   -> recommendation for a player-perspective battle state
                         (schema: examples/recommend_state.json)
    POST /lead        -> lead recommendation at team preview
                         (schema: examples/lead_state.json; needs models/lead_model.json)

Run with:
    python -m src.api.server            # listens on http://127.0.0.1:8765
    python -m src.api.server --log-file logs/recommendations.jsonl

With ``--log-file``, every /recommend and /lead call appends one JSON line holding the
state the extension sent and the recommendation returned, for offline review.

Only the standard library is used, so no web framework needs installing.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.recommendation.engine import Recommender
from src.recommendation.leads import LEAD_FILE, LeadRecommender


DEFAULT_PORT = 8765
MAX_BODY_BYTES = 1_000_000
log = logging.getLogger("battlesense.api")


class RecommendationLog:
    """Appends one JSON line per recommendation; safe across handler threads."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, state: Any, result: dict[str, Any], endpoint: str = "/recommend") -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(), "state": state, "result": result}
        if endpoint != "/recommend":
            entry["endpoint"] = endpoint
        line = json.dumps(entry) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def make_handler(
    recommender: Recommender,
    recommendation_log: RecommendationLog | None = None,
    lead_recommender: LeadRecommender | None = None,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "BattleSense/1.0"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802 (http.server naming)
            self._send(HTTPStatus.NO_CONTENT, {})

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(HTTPStatus.OK, {"status": "ok"})
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/recommend":
                handle = recommender.recommend
            elif self.path == "/lead" and lead_recommender is not None:
                handle = lead_recommender.recommend
            elif self.path == "/lead":
                self._send(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": f"no lead model; run python -m src.recommendation.leads build (needs {LEAD_FILE})"},
                )
                return
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(HTTPStatus.BAD_REQUEST, {"error": "missing or oversized body"})
                return
            try:
                state = json.loads(self.rfile.read(length))
                result = handle(state)
            except json.JSONDecodeError as error:
                self._send(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {error}"})
            except (KeyError, TypeError, ValueError) as error:
                self._send(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"bad battle state: {error!r}"})
            except Exception as error:  # keep the server alive for the next turn
                log.exception("recommendation failed")
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": repr(error)})
            else:
                self._send(HTTPStatus.OK, result)
                if recommendation_log is not None:
                    try:
                        recommendation_log.write(state, result, self.path)
                    except OSError:
                        log.exception("could not write the recommendation log")

        def log_message(self, format: str, *args: Any) -> None:
            log.info("%s %s", self.address_string(), format % args)

    return Handler


def make_server(
    recommender: Recommender,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    recommendation_log: RecommendationLog | None = None,
    lead_recommender: LeadRecommender | None = None,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(recommender, recommendation_log, lead_recommender))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--log-file", type=Path, default=None, help="append each state and recommendation to this JSONL file"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    recommendation_log = RecommendationLog(args.log_file) if args.log_file else None
    recommender = Recommender(model_dir=args.model_dir)
    lead_recommender = None
    if (args.model_dir / LEAD_FILE).exists():
        lead_recommender = LeadRecommender.load(recommender, args.model_dir)
    else:
        print(f"No {args.model_dir / LEAD_FILE}: /lead is off", flush=True)
    server = make_server(recommender, args.host, args.port, recommendation_log, lead_recommender)
    print(f"BattleSense API listening on http://{args.host}:{args.port}", flush=True)
    if recommendation_log:
        print(f"Logging recommendations to {recommendation_log.path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

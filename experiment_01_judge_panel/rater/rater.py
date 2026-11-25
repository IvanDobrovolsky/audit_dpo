"""Serve the labelling page and the audit pairs on 127.0.0.1:8329; labels stay in the browser until downloaded."""

import http.server
import json
import logging
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import pandas as pd

import audit_dpo.log
from experiment_01_judge_panel import config

logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("rater.html")
PORT = 8329


def routes(sheet: pd.DataFrame) -> dict[str, tuple[str, bytes]]:
    """Return what the server sends for each path: the page, and the sheet's pairs as JSON without any label."""
    pairs = sheet[["id", "instruction", "response_A", "response_B"]].to_dict("records")
    return {
        "/": ("text/html; charset=utf-8", PAGE.read_bytes()),
        "/sheet.json": ("application/json", json.dumps(pairs, ensure_ascii=False).encode("utf-8")),
    }


def stop_running() -> None:
    """Ask a labelling page already serving on PORT to stop, and wait until the port is free; do nothing if none is."""
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/quit", timeout=2).read()
    except OSError:  # nothing answers on the port
        return
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=0.2)
        except OSError:
            return
        time.sleep(0.1)


def serve(sheet: pd.DataFrame) -> None:
    """Serve the page for these pairs on this machine only, until Ctrl-C or until a newer page takes over."""
    files = routes(sheet) | {"/quit": ("text/plain", b"stopping")}

    class Handler(http.server.BaseHTTPRequestHandler):
        """Answer GET requests from the routes; /quit stops this server so that a newer one can start."""

        def do_GET(self) -> None:  # noqa: N802
            """Send the file at the path, or a 404."""
            if self.path == "/quit":
                threading.Thread(target=self.server.shutdown).start()
            content_type, body = files.get(self.path, ("text/plain", b"not found"))
            self.send_response(200 if self.path in files else 404)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            """Log nothing."""

    stop_running()
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        raise SystemExit(
            f"rater: port {PORT} is used by another program ({e.strerror}); stop it and run again"
        ) from None
    with server:
        logger.info("labelling page at http://127.0.0.1:%s (%s pairs); Ctrl-C to stop", PORT, len(sheet))
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        server.serve_forever()
    logger.info("stopped; a newer labelling page took over the port")


def main() -> None:
    """Serve the audit's pairs, read from the first author's file (the three files hold the same pairs)."""
    sheet = pd.read_csv(config.LABELS / f"{config.AUTHORS[0]}.csv", dtype=str, keep_default_na=False)
    serve(sheet)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()

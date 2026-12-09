"""Serve the dashboard locally with one fixed, authenticated PicksNow action.

The published HTML stays a standalone snapshot. Only this loopback server can
run commands; it never accepts a command string or serves project files.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from single_run import single_run_lock, AlreadyRunningError


class DashboardServer(ThreadingHTTPServer):
    """Keep command state in memory; retain each run's complete log on disk."""

    def __init__(self, address, root=ROOT):
        super().__init__(address, Handler)
        self.root = Path(root)
        self.token = secrets.token_urlsafe(32)
        self.guard = threading.Lock()
        self.state = {"status": "idle", "message": "Ready to refresh lines and generate today's picks."}

    @property
    def origin(self):
        return f"http://127.0.0.1:{self.server_port}"

    def snapshot_version(self):
        """Expose only the generated dashboard version for automatic refresh."""
        path = self.root / 'output/dashboard_pro.html'
        with path.open(encoding='utf-8') as handle:
            header = handle.read(4096)
        match = re.search(r'<meta name="dashboard-version" content="([a-f0-9]{64})">', header)
        return match.group(1) if match else str(path.stat().st_mtime_ns)

    def start_picks(self):
        """Reject duplicate clicks and an already active daily pipeline."""
        with self.guard:
            if self.state["status"] == "running":
                return False
            try:
                with single_run_lock(self.root / "logs" / "run_daily.lock"):
                    pass
            except AlreadyRunningError:
                self.state = {"status": "busy", "message": "The daily pipeline is already running. Wait for it to finish, then try again."}
                return False
            self.state = {"status": "running", "message": "Refreshing FanDuel lines and generating picks..."}
            threading.Thread(target=self.run_picks, daemon=True).start()
            return True

    def run_picks(self):
        """Use the protected operator action, then rebuild even after a failure."""
        log = self.root / "logs" / f"dashboard_picks_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        with self.guard:
            self.state["log"] = log.name
        code, rebuild_code = None, None
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w", encoding="utf-8") as handle:
                try:
                    code = subprocess.run(
                        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                         str(self.root / "scripts" / "project_operator.ps1"), "-Action", "PicksNow"],
                        cwd=self.root, stdout=handle, stderr=subprocess.STDOUT,
                    ).returncode
                except OSError as exc:
                    handle.write(f"Could not start PicksNow: {exc}\n")
                    handle.flush()
                rebuild_code = subprocess.run(
                    [sys.executable, str(self.root / "scripts" / "build_dashboard.py")],
                    cwd=self.root, stdout=handle, stderr=subprocess.STDOUT,
                ).returncode
            message = ("Picks run finished. Dashboard refreshed. Research mode may produce an empty betting card."
                       if code == 0 and rebuild_code == 0 else
                       f"Run failed (command exit {code}, dashboard rebuild exit {rebuild_code}). See the run log.")
        except Exception as exc:
            message = f"Could not finish the run: {exc}"
        with self.guard:
            self.state = {"status": "success" if code == 0 and rebuild_code == 0 else "error",
                          "message": message, "log": log.name}


class Handler(BaseHTTPRequestHandler):
    """Allow only our page and same-origin, token-protected API calls."""

    def respond(self, code, body, content_type="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def valid_host(self):
        return self.headers.get("Host") == self.server.origin.removeprefix("http://")

    def do_GET(self):
        if not self.valid_host():
            return self.respond(403, '{}')
        if self.path in ("/", "/dashboard_pro.html", "/output/dashboard_pro.html",
                         "/dashboard_latest.html", "/output/dashboard_latest.html"):
            try:
                html = (self.server.root / "output" / "dashboard_pro.html").read_text(encoding="utf-8")
            except OSError:
                return self.respond(503, '{"message":"Build the dashboard with run_dashboard.bat first."}')
            config = json.dumps({"token": self.server.token, "version": self.server.snapshot_version()})
            html = html.replace("<head>", f"<head><script>window.__LOCAL_RUNNER__={config};</script>", 1)
            return self.respond(200, html, "text/html")
        if self.path == "/api/version":
            try:
                return self.respond(200, json.dumps({"version": self.server.snapshot_version()}))
            except OSError:
                return self.respond(503, '{"message":"Dashboard unavailable"}')
        if self.path == "/api/status":
            with self.server.guard:
                state = dict(self.server.state)
            return self.respond(200, json.dumps(state))
        if self.path == "/api/log":
            with self.server.guard:
                name = self.server.state.get("log")
            if name:
                try:
                    contents = (self.server.root / "logs" / name).read_text(encoding="utf-8", errors="replace")
                except FileNotFoundError:
                    contents = "Starting run..."
                return self.respond(200, contents, "text/plain")
        return self.respond(404, '{}')

    def do_POST(self):
        if (not self.valid_host() or self.headers.get("Origin") != self.server.origin
                or not secrets.compare_digest(self.headers.get("X-Runner-Token", ""), self.server.token)):
            return self.respond(403, '{}')
        if self.path != "/api/picks":
            return self.respond(404, '{}')
        started = self.server.start_picks()
        with self.server.guard:
            state = dict(self.server.state)
        self.respond(202 if started else 409, json.dumps(state))


def main(argv=None):
    """Open the single local console, reusing an existing server for this root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    # One server per workspace. A second launcher simply reopens the existing URL.
    try:
        with single_run_lock(ROOT / "logs" / "dashboard_server.lock"):
            server = DashboardServer(("127.0.0.1", args.port))
            print(f"Dashboard: {server.origin} (keep this window open)", flush=True)
            if not args.no_browser:
                webbrowser.open(server.origin)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    except AlreadyRunningError:
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{args.port}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Real-browser tests of the crawler, against local servers only.

Each capture runs in a child process: a deadlock inside Playwright's sync API cannot be interrupted from the same
process, so it would hang the whole test run instead of failing one test.
"""
import http.server
import multiprocessing
import socket
import threading
import time
from pathlib import Path

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from app import safe_crawler

CAPTURE_LIMIT_S = 60  # a normal local capture takes about 10 seconds, including the start of the child process
TEXT = "<p>An ordinary page with enough visible text to pass the quality checks of the crawler.</p>" * 5


@pytest.fixture(scope="module", autouse=True)
def chromium():
    with sync_playwright() as playwright:
        try:
            playwright.chromium.launch(headless=True).close()
        except PlaywrightError as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Chromium is not installed: python -m playwright install chromium")
            raise


@pytest.fixture
def serve_page():
    """Serve one HTML body on 127.0.0.1 and return its address."""
    servers = []

    def start(body: str) -> str:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                data = f"<!doctype html><title>Local page</title><body>{TEXT}{body}</body>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}/"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def allow_local_addresses(set_attribute=setattr):
    """The crawler refuses 127.0.0.1, where the test servers run. WebSockets stay refused by the gate."""
    set_attribute(safe_crawler, "validate_public_url", lambda value: value)
    set_attribute(safe_crawler, "_public_records",
                  lambda host, port: socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))


def _capture_in_child(sender, url: str, folder: str, timeout_ms: int, overhead_s: float | None):
    allow_local_addresses()  # child process only
    if overhead_s is not None:
        safe_crawler.ATTEMPT_OVERHEAD_S = overhead_s
    result = safe_crawler.capture_public(url, Path(folder), enable_browser=True, enable_requests=False,
                                         timeout_ms=timeout_ms, requests_timeout_s=5)
    sender.send({key: result[key] for key in ("html", "html_status", "screenshot_status")})


def capture(url: str, folder: Path, *, timeout_ms: int = 10_000, overhead_s: float | None = None) -> dict:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_capture_in_child, args=(sender, url, str(folder), timeout_ms, overhead_s))
    child.start()
    sender.close()  # so that a crashed child ends the wait at once
    try:
        if not receiver.poll(CAPTURE_LIMIT_S):
            pytest.fail(f"The capture was still running after {CAPTURE_LIMIT_S} s")
        return receiver.recv()
    finally:
        child.join(5)
        child.kill()


def test_page_with_websocket_is_captured_without_reaching_the_socket_server(serve_page, tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as socket_server:
        url = serve_page(f"""<script>
            const socket = new WebSocket("ws://127.0.0.1:{socket_server.getsockname()[1]}/feed");
            socket.onopen = () => socket.send("hello");
            document.body.dataset.socket = "requested";
        </script>""")
        result = capture(url, tmp_path)

        assert 'data-socket="requested"' in result["html"]  # the page really asked for a socket
        assert (result["html_status"], result["screenshot_status"]) == ("CAPTURED", "CAPTURED")
        # A connection that was made would be waiting here, although nothing accepted it yet.
        socket_server.settimeout(.5)
        with pytest.raises(TimeoutError):
            socket_server.accept()


def test_websockets_of_workers_do_not_reach_the_socket_server(serve_page, tmp_path):
    """Playwright's own WebSocket routing does not see workers: only the browser's proxy (the gate) stops these."""
    with socket.create_server(("127.0.0.1", 0)) as socket_server:
        address = f"ws://127.0.0.1:{socket_server.getsockname()[1]}"
        url = serve_page(f"""<script>
            const code = (name) => URL.createObjectURL(new Blob(
                [`new WebSocket("{address}/${{name}}").onopen = function () {{ this.send("hello"); }};`],
                {{type: "text/javascript"}}));
            new Worker(code("dedicated"));
            new SharedWorker(code("shared"));
            new Worker(URL.createObjectURL(new Blob(
                [`new Worker(URL.createObjectURL(new Blob([${{JSON.stringify(
                    `new WebSocket("{address}/nested")`)}}], {{type: "text/javascript"}})));`],
                {{type: "text/javascript"}})));
            document.body.dataset.workers = "started";
        </script>""")
        result = capture(url, tmp_path)

        assert 'data-workers="started"' in result["html"]
        assert (result["html_status"], result["screenshot_status"]) == ("CAPTURED", "CAPTURED")
        socket_server.settimeout(.5)
        with pytest.raises(TimeoutError):
            socket_server.accept()


def test_page_stuck_in_a_script_is_stopped_by_the_time_limit(serve_page, tmp_path):
    url = serve_page("<script>setTimeout(() => { while (true) {} }, 500)</script>")
    result = capture(url, tmp_path, timeout_ms=3000, overhead_s=1)  # limit: 2 * (3 + 1) = 8 seconds

    assert result["html"] is None
    assert (result["html_status"], result["screenshot_status"]) == ("BROWSER_TIMEOUT", "BROWSER_TIMEOUT")


def test_html_fallback_stops_a_server_that_sends_one_byte_at_a_time(monkeypatch):
    """Each byte arrives before the read timeout, so only the total time limit can end this download."""
    class Slow(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            for byte in TEXT.encode()[:60]:  # 60 * 0.3 s = 18 s without the limit
                self.wfile.write(bytes([byte]))
                self.wfile.flush()
                time.sleep(.3)

        def log_message(self, *args):
            pass

    allow_local_addresses(monkeypatch.setattr)  # undone after the test
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with safe_crawler.requests.Session() as session:
            started = time.monotonic()
            html, rec = safe_crawler.requests_attempt(session, f"http://127.0.0.1:{server.server_port}/", timeout_s=1)
            elapsed = time.monotonic() - started
    finally:
        server.shutdown()
        server.server_close()

    assert html is None and rec["html_status"] == "REQUEST_TIMEOUT"
    assert elapsed < safe_crawler.REQUESTS_TOTAL_FACTOR * 1 + 2

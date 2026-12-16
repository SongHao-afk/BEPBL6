"""Isolated-per-job browser capture + bounded requests fallback.

Returns independent HTML and image artifacts, matching the original U-PIG
capture-quality definitions without introducing fake modalities.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import select
import signal
import socket
import socketserver
import subprocess
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.parse import urljoin

import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from . import upig_model as model
from .url_safety import UnsafeURL, validate_public_url

log = logging.getLogger(__name__)
MAX_BROWSER_REQUESTS = 150
MAX_BROWSER_NAVIGATIONS = 8
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 1_000_000
ATTEMPT_OVERHEAD_S = 30  # one browser attempt besides navigation: page settling (14 s) and screenshot (15 s)
CONNECT_TIMEOUT_S = 5  # per address
REQUESTS_TOTAL_FACTOR = 3  # the HTML-only fallback may take this many times its per-read timeout in all


def _route_guard(context, blocked: list[str]):
    """Block private network requests, suspicious schemes and excessive traffic."""
    seen = 0
    nav = 0
    checked: set[str] = set()

    def handle(route):
        nonlocal seen, nav
        req = route.request
        seen += 1
        if req.is_navigation_request():
            nav += 1
        if seen > MAX_BROWSER_REQUESTS or nav > MAX_BROWSER_NAVIGATIONS:
            blocked.append("BROWSER_REQUEST_LIMIT")
            route.abort()
            return
        if req.resource_type == "media":
            route.abort()
            return
        try:
            # Check every outbound host and top-level redirect, not just the user input.
            u = req.url
            if u not in checked:
                validate_public_url(u)
                checked.add(u)
        except UnsafeURL as exc:
            blocked.append(f"BLOCKED_OUTBOUND_URL: {str(exc)[:100]}")
            route.abort()
            return
        route.continue_()

    context.route("**/*", handle)
    if hasattr(context, "route_web_socket"):
        # A routed socket reaches the server only if the handler calls connect_to_server(), so doing nothing blocks it:
        # the page sees an open socket that stays silent. Never make a sync call such as ws.close() here. This handler
        # runs inside Playwright's event loop, and the call would wait for that same loop forever.
        context.route_web_socket("**/*", lambda ws: None)


def _public_records(host: str, port: int) -> list[tuple]:
    """Address records of ``host``; UnsafeURL if the name, the port or any of the addresses is not allowed."""
    name = f"[{host}]" if ":" in host else host
    validate_public_url(f"{'https' if port == 443 else 'http'}://{name}:{port}/")
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for record in records:
        if not ipaddress.ip_address(record[4][0].split("%", 1)[0]).is_global:
            raise UnsafeURL("DNS returned a private, loopback or non-public IP address")
    return records


def _connect_public(host: str, port: int, limit_s: float) -> socket.socket:
    """Connect to an address that was itself checked, so a different DNS answer cannot replace it afterwards."""
    deadline = time.monotonic() + limit_s
    error = TimeoutError("Connection time limit reached")
    for family, kind, protocol, _, address in _public_records(host, port):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock = socket.socket(family, kind, protocol)
        try:
            sock.settimeout(min(CONNECT_TIMEOUT_S, remaining))
            sock.connect(address)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except OSError as exc:
            sock.close()
            error = exc
    raise error


def _read_exactly(sock: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data


class _GateHandler(socketserver.BaseRequestHandler):
    def handle(self):
        target = "WebSocket"
        try:
            host, port = self._socks_target()
            target = f"{host}:{port}"
            with _connect_public(host, port, 2 * CONNECT_TIMEOUT_S) as upstream:
                self.server.upstreams.append(upstream)
                self.request.sendall(b"\x05\x00\x00\x01" + bytes(6))
                upstream.settimeout(None)
                self._relay(upstream)
        except UnsafeURL as exc:
            self.server.refused.append(f"BLOCKED_CONNECTION: {target[:100]}: {str(exc)[:100]}")
        except (OSError, ValueError):
            pass  # the browser sees a failed connection

    def _socks_target(self) -> tuple[str, int]:
        version, methods = _read_exactly(self.request, 2)
        if version == 4:  # see launch_args
            raise UnsafeURL("WebSockets are blocked")
        _read_exactly(self.request, methods)
        self.request.sendall(b"\x05\x00")
        _, command, _, kind, size = _read_exactly(self.request, 5)
        if command != 1 or kind != 3:  # Chromium always asks for a TCP connection and sends the host as text
            raise ConnectionError("Unsupported SOCKS request")
        host = _read_exactly(self.request, size).decode("ascii")
        return host, int.from_bytes(_read_exactly(self.request, 2), "big")

    def _relay(self, upstream: socket.socket):
        browser = self.request
        while True:
            readable = select.select([browser, upstream], [], [])[0]
            if browser in readable:
                data = browser.recv(65_536)
                if not data:
                    return
                upstream.sendall(data)
            if upstream in readable:
                data = upstream.recv(65_536)
                if not data:
                    browser.shutdown(socket.SHUT_WR)
                    while browser.recv(65_536):  # closing with unread data would also drop the end of the response
                        pass
                    return
                browser.sendall(data)


class _BrowserGate(socketserver.ThreadingTCPServer):
    """Local SOCKS5 proxy that carries every connection of the browser and refuses non-public targets and WebSockets.

    ``_route_guard`` works on the requests Playwright shows it. That leaves out WebSockets opened by a worker, all
    requests of a shared worker, redirects and WebRTC. The browser itself sends those through its proxy.
    """
    daemon_threads = True
    request_queue_size = 128

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _GateHandler)
        self.refused: list[str] = []
        self.upstreams: list[socket.socket] = []

    @property
    def launch_args(self) -> list[str]:
        gate = f"127.0.0.1:{self.server_address[1]}"
        return [
            # Chromium sends ws:// and wss:// to the "socks" entry. SOCKS4 there tells the gate that a connection is for
            # a WebSocket, and keeps WebSockets out of the HTTP/2 connections that https:// already has open.
            f"--proxy-server=http=socks5://{gate};https=socks5://{gate};socks=socks4://{gate}",
            "--proxy-bypass-list=<-loopback>",  # by default Chromium connects to loopback addresses without the proxy
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",  # WebRTC would send UDP past the proxy
        ]


@contextmanager
def _browser_gate():
    with _BrowserGate() as gate:
        threading.Thread(target=gate.serve_forever, args=(.05,), daemon=True).start()
        try:
            yield gate
        finally:
            gate.shutdown()
            for upstream in gate.upstreams:
                with suppress(OSError):
                    upstream.shutdown(socket.SHUT_RDWR)  # ends a relay that a silent server still holds


def _limit_browser_time(browser, limit_s: float, expired: threading.Event) -> threading.Timer | None:
    """Kill the browser after ``limit_s`` seconds unless the returned timer is cancelled first.

    ``page.title()`` and ``page.content()`` have no timeout: without this, a page stuck in an endless script would block
    the only scan worker forever. Playwright's sync API must not be used from another thread, so the timer only kills
    the process, and the pending call then fails by itself.
    """
    try:
        session = browser.new_browser_cdp_session()
        processes = session.send("SystemInfo.getProcessInfo")["processInfo"]
        session.detach()
        pid = next(p["id"] for p in processes if p["type"] == "browser")
    except Exception as exc:
        log.warning("No time limit for this capture, browser process not found: %s", type(exc).__name__)
        return None

    def kill():
        expired.set()
        log.warning("Capture exceeded %.0f s; killing the browser", limit_s)
        # The whole tree, like Playwright does: a renderer stuck in a script outlives the browser process.
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(pid, signal.SIGKILL)  # Playwright starts the browser as a process group leader

    timer = threading.Timer(limit_s, kill)
    timer.daemon = True
    timer.start()
    return timer


def browser_attempt(browser, url: str, goto_mode: str, shot_path: Path, timeout_ms: int):
    rec = dict(method="playwright_" + goto_mode, final_url="", http_status=None,
               html_status="NOT_CAPTURED", screenshot_status="NOT_CAPTURED",
               error="", elapsed_s=0, blocked_network=[], stable=False, wait_ms=0)
    started = time.perf_counter()
    html, image = None, None
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 900},
        device_scale_factor=1,
        user_agent=model.CRAWL_USER_AGENT,
        accept_downloads=False,
        service_workers="block",
        ignore_https_errors=True,
    )
    page = None
    try:
        _route_guard(ctx, rec["blocked_network"])
        page = ctx.new_page()
        page.on("dialog", lambda d: d.dismiss())
        try:
            response = page.goto(url, wait_until=goto_mode, timeout=timeout_ms)
        except PlaywrightTimeout as exc:
            response = None
            rec["error"] = f"Navigation timeout: {str(exc)[:150]}"
        rec["http_status"] = response.status if response is not None else None
        rec["final_url"] = page.url
        if response is not None and response.status in (403, 429):
            rec["html_status"] = rec["screenshot_status"] = f"HTTP_{response.status}_BLOCKED"
            return html, image, rec
        if response is not None and response.status >= 400:
            rec["html_status"] = rec["screenshot_status"] = f"HTTP_{response.status}"
            return html, image, rec
        waited, stable, visible = model.wait_until_stable(page)
        rec["wait_ms"], rec["stable"] = waited, stable
        rec["final_url"] = page.url
        html_candidate = page.content()[:MAX_HTML_BYTES]
        good, html_status, _ = model.page_quality(html_candidate, visible, page.title() or "")
        rec["html_status"] = html_status
        if html_status == "BOT_CHALLENGE":
            rec["screenshot_status"] = html_status
            return html, image, rec
        if good:
            html = html_candidate
        if html_status not in ("ERROR_PAGE", "BOT_CHALLENGE") and (good or len(visible.strip()) >= 20):
            try:
                page.screenshot(path=str(shot_path), full_page=False,
                                animations="disabled", timeout=15000)
                ok, status, _ = model.screenshot_quality(shot_path)
                rec["screenshot_status"] = "CAPTURED_VIEWPORT" if ok else status
                if ok:
                    image = shot_path
                else:
                    shot_path.unlink(missing_ok=True)
            except Exception as exc:
                rec["screenshot_status"] = "SCREENSHOT_FAILED"
                rec["error"] += f"; Screenshot error: {str(exc)[:130]}"
        return html, image, rec
    except Exception as exc:
        rec["error"] += f"; {type(exc).__name__}: {str(exc)[:180]}"
        return html, image, rec
    finally:
        if page is not None:
            try:
                if not rec["final_url"]:
                    rec["final_url"] = page.url
                page.close()
            except Exception:
                pass
        ctx.close()
        rec["elapsed_s"] = round(time.perf_counter() - started, 2)


class _Cutoff:
    """Opens connections to public addresses and breaks all of them when the time limit is reached.

    A ``requests`` timeout applies to each read, so a server that sends one byte at a time never triggers it.
    """

    def __init__(self, limit_s: float):
        self.deadline = time.monotonic() + limit_s
        self.expired = threading.Event()
        self._handles: list[socket.socket] = []
        self._timer = threading.Timer(limit_s, self._cut)
        self._timer.daemon = True
        self._timer.start()

    def connect(self, host: str, port: int) -> socket.socket:
        sock = _connect_public(host, port, self.deadline - time.monotonic())
        self._handles.append(sock.dup())  # a second handle on the same connection: TLS takes over the first one
        if self.expired.is_set():
            self._cut()
        return sock

    def _cut(self):
        self.expired.set()
        for handle in list(self._handles):
            with suppress(OSError):
                handle.shutdown(socket.SHUT_RDWR)

    def close(self):
        self._timer.cancel()
        for handle in self._handles:
            handle.close()


class _CutoffAdapter(HTTPAdapter):
    def __init__(self, cutoff: _Cutoff):
        self._cutoff = cutoff
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        cutoff = self._cutoff

        # The same extension point that urllib3 uses for its own SOCKS support.
        class Connection(HTTPConnection):
            def _new_conn(self):
                return cutoff.connect(self.host, self.port)

        class SecureConnection(HTTPSConnection):
            def _new_conn(self):
                return cutoff.connect(self.host, self.port)

        class Pool(HTTPConnectionPool):
            ConnectionCls = Connection

        class SecurePool(HTTPSConnectionPool):
            ConnectionCls = SecureConnection

        self.poolmanager.pool_classes_by_scheme = {"http": Pool, "https": SecurePool}


def requests_attempt(session: requests.Session, url: str, timeout_s: int):
    rec = dict(method="requests_get", final_url="", http_status=None,
               html_status="REQUEST_ERROR", screenshot_status="NOT_AVAILABLE",
               error="", elapsed_s=0)
    started = time.perf_counter()
    current = url
    cutoff = _Cutoff(REQUESTS_TOTAL_FACTOR * timeout_s)  # covers connecting, headers, all redirects and the body
    for scheme in ("http://", "https://"):
        session.mount(scheme, _CutoffAdapter(cutoff))
    try:
        for _ in range(MAX_REDIRECTS + 1):
            validate_public_url(current)
            with session.get(current, timeout=(min(5, timeout_s), timeout_s),
                             allow_redirects=False, stream=True) as response:
                rec["final_url"] = response.url
                rec["http_status"] = response.status_code
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        rec["html_status"] = "REDIRECT_MISSING_LOCATION"
                        return None, rec
                    current = urljoin(current, location)
                    validate_public_url(current)
                    continue
                if response.status_code in (403, 429):
                    rec["html_status"] = f"HTTP_{response.status_code}_BLOCKED"
                    return None, rec
                if response.status_code >= 400:
                    rec["html_status"] = f"HTTP_{response.status_code}"
                    return None, rec
                content_type = response.headers.get("content-type", "").lower()
                if content_type and not any(s in content_type for s in ("text/html", "application/xhtml")):
                    rec["html_status"] = "NON_HTML_CONTENT"
                    return None, rec
                data = bytearray()
                for chunk in response.iter_content(chunk_size=16_384):
                    data.extend(chunk[:max(0, MAX_HTML_BYTES - len(data))])
                    if len(data) >= MAX_HTML_BYTES:
                        break
                if cutoff.expired.is_set():  # a broken connection can look like the normal end of the page
                    raise requests.Timeout("Total time limit reached")
                html = bytes(data).decode(response.encoding or "utf-8", errors="replace")
                ok, status, _ = model.page_quality(html)
                rec["html_status"] = status
                return (html if ok else None), rec
        rec["html_status"] = "TOO_MANY_REDIRECTS"
    except UnsafeURL as exc:
        rec["html_status"] = "BLOCKED_OUTBOUND_URL"
        rec["error"] = str(exc)[:160]
    except requests.RequestException as exc:
        if cutoff.expired.is_set() or isinstance(exc, requests.Timeout):
            rec["html_status"] = "REQUEST_TIMEOUT"
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    finally:
        cutoff.close()
        rec["elapsed_s"] = round(time.perf_counter() - started, 2)
    return None, rec


def capture_public(url: str, scratch_dir: Path, *, enable_browser: bool,
                   enable_requests: bool, timeout_ms: int, requests_timeout_s: int):
    validate_public_url(url)
    html, image = None, None
    html_info, image_info = None, None
    attempts = []
    blocked = False
    if enable_browser:
        expired = threading.Event()
        try:
            with _browser_gate() as gate, sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, args=gate.launch_args)
                timer = _limit_browser_time(browser, 2 * (timeout_ms / 1000 + ATTEMPT_OVERHEAD_S), expired)
                try:
                    for idx, wait_mode in enumerate(("domcontentloaded", "commit")):
                        candidate = scratch_dir / f"candidate_{idx}.png"
                        h, im, rec = browser_attempt(browser, url, wait_mode, candidate, timeout_ms)
                        rec["blocked_network"] += gate.refused
                        attempts.append(rec)
                        if rec["html_status"] in model.CAPTURE_BLOCKED:
                            blocked = True
                            break
                        if h is not None:
                            html, html_info = h, rec
                        if im is not None:
                            image, image_info = im, rec
                        if html is not None and image is not None:
                            break
                        if expired.is_set():
                            raise TimeoutError("Browser time limit reached")
                finally:
                    if timer is not None:
                        timer.cancel()
                        timer.join()  # a kill in progress must end before the process id can be reused
                    browser.close()
        except Exception as exc:
            log.warning("Browser unavailable; trying safe HTML-only fallback: %s", type(exc).__name__)
            status = "BROWSER_TIMEOUT" if expired.is_set() else "BROWSER_UNAVAILABLE"
            attempts.append(dict(method="browser_launch", final_url="", http_status=None,
                                 html_status=status, screenshot_status=status,
                                 error=f"{type(exc).__name__}: {str(exc)[:140]}"))
    if enable_requests and html is None and not blocked:
        with requests.Session() as session:
            session.trust_env = False  # do not let HTTP_PROXY route requests to an internal proxy
            session.headers.update({
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                "Accept-Language": "en-US,en;q=0.8",
                "User-Agent": model.CRAWL_USER_AGENT,
            })
            h, rec = requests_attempt(session, url, requests_timeout_s)
            attempts.append(rec)
            if h is not None:
                if image_info is None or model.same_page(rec["final_url"], image_info["final_url"]):
                    html, html_info = h, rec
                else:
                    rec["html_status"] = "CROSS_MODAL_DIFFERENT_FINAL_URL"
    # If a subsequent browser attempt landed elsewhere, do not combine modalities.
    if html_info and image_info and not model.same_page(html_info["final_url"], image_info["final_url"]):
        image = None
        image_info = None
        image_status = "DIFFERENT_FINAL_URL_SKIPPED"
    else:
        image_status = "CAPTURED" if image else model.status_from_attempts(attempts, "image")
    if html is not None:
        (scratch_dir / "page.html").write_text(html, encoding="utf-8", errors="replace")
    info = html_info or image_info or (attempts[-1] if attempts else {})
    return {
        "html": html,
        "screenshot": image,
        "final_url": info.get("final_url") or None,
        "http_status": info.get("http_status"),
        "html_status": "CAPTURED" if html is not None else model.status_from_attempts(attempts, "html"),
        "screenshot_status": image_status,
        "attempts": len(attempts),
        "crawl_warning": _crawl_warning(attempts),
    }


def _crawl_warning(attempts: list[dict]) -> str | None:
    for rec in attempts:
        if rec.get("blocked_network"):
            return "An outbound page request was blocked by network safety rules"
    return None

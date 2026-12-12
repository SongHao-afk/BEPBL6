"""Isolated-per-job browser capture + bounded requests fallback.

Returns independent HTML and image artifacts, matching the original U-PIG
capture-quality definitions without introducing fake modalities.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

from . import upig_model as model
from .url_safety import UnsafeURL, validate_public_url

log = logging.getLogger(__name__)
MAX_BROWSER_REQUESTS = 150
MAX_BROWSER_NAVIGATIONS = 8
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 1_000_000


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
        context.route_web_socket("**/*", lambda ws: ws.close())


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


def requests_attempt(session: requests.Session, url: str, timeout_s: int):
    rec = dict(method="requests_get", final_url="", http_status=None,
               html_status="REQUEST_ERROR", screenshot_status="NOT_AVAILABLE",
               error="", elapsed_s=0)
    started = time.perf_counter()
    current = url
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
                html = bytes(data).decode(response.encoding or "utf-8", errors="replace")
                ok, status, _ = model.page_quality(html)
                rec["html_status"] = status
                return (html if ok else None), rec
        rec["html_status"] = "TOO_MANY_REDIRECTS"
    except UnsafeURL as exc:
        rec["html_status"] = "BLOCKED_OUTBOUND_URL"
        rec["error"] = str(exc)[:160]
    except requests.RequestException as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    finally:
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
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                try:
                    for idx, wait_mode in enumerate(("domcontentloaded", "commit")):
                        candidate = scratch_dir / f"candidate_{idx}.png"
                        h, im, rec = browser_attempt(browser, url, wait_mode, candidate, timeout_ms)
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
                finally:
                    browser.close()
        except Exception as exc:
            log.warning("Browser unavailable; trying safe HTML-only fallback: %s", type(exc).__name__)
            attempts.append(dict(method="browser_launch", final_url="", http_status=None,
                                 html_status="BROWSER_UNAVAILABLE", screenshot_status="BROWSER_UNAVAILABLE",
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

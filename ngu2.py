#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch-test 16 websites with the SAME U-PIG Custom CNN detector as FastAPI.

Place this file in your backend root, next to ``app/`` and ``models/``.

Required checkpoints in models/ (from the SAME Custom CNN Kaggle run):
    upig_phase1_best.pt
    upig_phase2_best.pt
    decision_thresholds_from_val.json

This script imports ``app.upig_model.UPIGDetector`` and reuses its model,
preprocessing and validation thresholds. It does NOT load the old MobileNetV3
resume checkpoint, Qwen or XAI.

Examples:
    python test_16_urls_upig_customcnn.py
    python test_16_urls_upig_customcnn.py --only 1,2,16
    python test_16_urls_upig_customcnn.py --resume
    python test_16_urls_upig_customcnn.py --url-only
    python test_16_urls_upig_customcnn.py --crawl-only

Real-web capture uses temporary isolated Playwright browser contexts (no sign-in,
no form submission); requests is a fallback when HTML is unavailable. Websites
may show CAPTCHAs, block bots, or redirect, in which case missing modalities are
NOT fabricated: the trained model falls back to the supported URL mode.

The 16 BENIGN reference labels below are supplied by the user, not independently
verified ground truth. Results are model predictions, not security certificates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DEFAULT_OUT = ROOT / "result_16_urls_upig_customcnn"
MODES = ("url", "url_html", "url_image", "full")

TEST_URLS = [
    'https://www.obscure.org/',
    'https://www.svpal.org/',
    'https://brooklynartlibrary.org/',
    'https://www.librarieswithoutborders.us/',
    'https://peopleofhope.us/',
    'https://anacostia.si.edu',
    'https://public.resource.org/',
    'https://libraryfreedom.org/',
    'https://www.anthropologie.com/dresses',
    'https://oldnavy.gap.com/browse/women/dresses-and-jumpsuits?cid=15292',
    'https://www.ae.com/us/en/c/women/womens',
    'https://www.ae.com/us/en/c/men/mens',
    'https://www.abercrombie.com/shop/us/womens-new-arrivals/',
    'https://www.levi.com/US/en_US/clothing/women/c/levi_clothing_women',
    'https://www.nike.com/w/womens-clothing-496ucz5e1x6z6ymx6',
    'https://www.target.com/c/dresses-women-s-clothing/-/N-5xtcg',
]
TEST_LABELS = ["BENIGN"] * len(TEST_URLS)
assert len(TEST_URLS) == len(TEST_LABELS) == 16


def load_custom_cnn_detector(models_dir: Path, device_preference: str = "auto"):
    """Import exactly the detector that the user's working FastAPI server uses."""
    module_file = ROOT / "app" / "upig_model.py"
    if not module_file.is_file():
        raise FileNotFoundError(
            f"Cannot find {module_file}. Put this script beside the app/ folder "
            "of the Custom CNN backend."
        )
    import torch
    from app.upig_model import UPIGDetector

    preference = device_preference.lower()
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or --device auto.")
    use_cuda = (preference == "cuda") or (preference == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    return UPIGDetector(models_dir, device)


# Web capture: quality filters and independent HTML/screenshot collection
# Reused from the uploaded batch script; model features come from app.upig_model.

CAPTURE_BLOCKED = {'HTTP_403_BLOCKED', 'HTTP_429_BLOCKED', 'BOT_CHALLENGE'}
BOT_MARKERS = (
    'verify you are human', 'verify that you are human',
    'checking your browser', 'just a moment', 'robot check',
    'press & hold', 'unusual traffic', 'you have been blocked',
    'cloudflare ray id', 'captcha challenge', 'complete the captcha',
    'please complete the security verification',
    'please enable javascript and cookies to continue',
)
PAGE_ERROR_MARKERS = (
    "this site can't be reached", "this page isn't working",
    'err_name_not_resolved', 'err_connection_refused',
    '502 bad gateway', '503 service unavailable', '504 gateway timeout',
)
# ROBUST PUBLIC-PAGE CAPTURE: HTML AND SCREENSHOT ARE INDEPENDENT
# ============================================================



# Browser capture deliberately does not alter model preprocessing.


PAGE_MIN_WAIT_MS = 3500
PAGE_STABLE_CHECK_MS = 1250
PAGE_STABLE_ROUNDS = 2
PAGE_MAX_WAIT_MS = 14000
CRAWL_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) '
    'Chrome/152.0.0.0 Safari/537.36'
)


def url_candidates(url):
    """Preserve URL identity. Do not rewrite host, scheme or query for testing."""
    return [normalize_input_url(url)]


def normalize_input_url(url):
    url = str(url).strip()
    if not re.match(r'^https?://', url, re.I):
        url = 'https://' + url
    return url


def page_quality(html, visible='', title=''):
    soup = BeautifulSoup(html or '', 'lxml')
    body = soup.body or soup
    for node in body.find_all(['script', 'style', 'noscript', 'template']):
        node.decompose()
    body_text = ' '.join(body.stripped_strings)[:12000]
    text = (visible or '').strip() or body_text
    lead = (title + '\n' + text[:2500] + '\n' + body_text[:1000]).lower()
    if any(marker in lead for marker in BOT_MARKERS):
        return False, 'BOT_CHALLENGE', len(text)
    if any(marker in lead[:500] for marker in PAGE_ERROR_MARKERS):
        return False, 'ERROR_PAGE', len(text)
    if not html or len(html) < 100:
        return False, 'EMPTY_HTML', len(text)
    if len(text) < 35 and not (soup.find('form') and soup.find('input')):
        return False, 'EMPTY_OR_JS_SHELL', len(text)
    return True, 'HTML_VALID', len(text)


def screenshot_quality(path):
    from PIL import Image
    with Image.open(path) as im:
        im.thumbnail((256, 256))
        arr = np.asarray(im.convert('RGB'), dtype=np.float32)
    white = float(np.mean(np.all(arr >= 248, axis=2)))
    black = float(np.mean(np.all(arr <= 7, axis=2)))
    stdev = float(arr.std())
    if white >= 0.99:
        return False, 'BLANK_WHITE', dict(white=white, black=black, std=stdev)
    if black >= 0.99:
        return False, 'BLANK_BLACK', dict(white=white, black=black, std=stdev)
    if stdev < 3.0:
        return False, 'BLANK_FLAT', dict(white=white, black=black, std=stdev)
    return True, 'IMAGE_VALID', dict(white=white, black=black, std=stdev)


def page_signature(page):
    try:
        title = page.title() or ''
        body = page.locator('body').inner_text(timeout=3000)
        normalized = re.sub(r'\s+', ' ', body).strip()
        sig = (page.url, title, hashlib.sha256(normalized.encode()).hexdigest(), len(normalized))
        return sig, body
    except Exception:
        return (page.url, '', '', 0), ''


def wait_until_stable(page):
    page.wait_for_timeout(PAGE_MIN_WAIT_MS)
    last = None
    stable = 0
    elapsed = PAGE_MIN_WAIT_MS
    body = ''
    while elapsed < PAGE_MAX_WAIT_MS:
        sig, body = page_signature(page)
        title = sig[1].strip().lower()
        low = body.strip().lower()
        loading = (len(body.strip()) < 60 or title in ('loading', 'loading...', 'please wait')
                   or low in ('loading', 'loading...', 'please wait'))
        stable = stable + 1 if sig == last and not loading else 0
        if stable >= PAGE_STABLE_ROUNDS:
            return elapsed, True, body
        last = sig
        step = min(PAGE_STABLE_CHECK_MS, PAGE_MAX_WAIT_MS - elapsed)
        page.wait_for_timeout(step)
        elapsed += step
    return elapsed, False, body


def browser_attempt(context, candidate, mode, timeout_ms, shot_path):
    record = dict(url=candidate, method='playwright_stable_' + mode, final_url='',
                  http_status=None, html_status='NOT_CAPTURED', screenshot_status='NOT_CAPTURED',
                  elapsed_s=0, error='', text_chars=0, image_stats={}, stable=False, wait_ms=0)
    start = time.perf_counter()
    page = context.new_page()
    html = None
    image = None
    try:
        page.on('dialog', lambda d: d.dismiss())
        # Media rarely influences rendered phishing-page layout. Leave CSS/images/JS enabled.
        page.route('**/*', lambda route: route.abort() if route.request.resource_type == 'media' else route.continue_())
        try:
            response = page.goto(candidate, wait_until=mode, timeout=timeout_ms)
        except PlaywrightTimeout as exc:
            response = None
            record['error'] = 'navigation timeout: ' + str(exc)[:160]
        record['http_status'] = response.status if response is not None else None
        if response is not None and response.status in (403, 429):
            status = f'HTTP_{response.status}_BLOCKED'
            record['html_status'] = record['screenshot_status'] = status
            return None, None, record
        if response is not None and response.status >= 400:
            status = f'HTTP_{response.status}'
            record['html_status'] = record['screenshot_status'] = status
            return None, None, record
        waited, stable, visible = wait_until_stable(page)
        record['wait_ms'], record['stable'] = waited, stable
        record['final_url'] = page.url
        title = page.title() or ''
        html_candidate = page.content()[:1_000_000]
        good, status, chars = page_quality(html_candidate, visible, title)
        record['html_status'], record['text_chars'] = status, chars
        if status == 'BOT_CHALLENGE':
            record['screenshot_status'] = status
            return None, None, record
        # Capture HTML and image consecutively from the SAME final page.
        if good:
            html = html_candidate
        if status not in ('ERROR_PAGE', 'BOT_CHALLENGE') and (good or len(visible.strip()) >= 20):
            try:
                page.screenshot(path=str(shot_path), full_page=False,
                                animations='disabled', timeout=20000)
                ok, quality, stats = screenshot_quality(shot_path)
                record['image_stats'] = stats
                record['screenshot_status'] = 'CAPTURED_VIEWPORT' if ok else quality
                if ok:
                    image = shot_path
                else:
                    shot_path.unlink(missing_ok=True)
            except Exception as exc:
                record['screenshot_status'] = 'SCREENSHOT_FAILED'
                record['error'] += '; screenshot: ' + str(exc)[:150]
        return html, image, record
    except Exception as exc:
        record['error'] += '; ' + f'{type(exc).__name__}: {str(exc)[:240]}'
        return html, image, record
    finally:
        record['elapsed_s'] = round(time.perf_counter() - start, 2)
        if not record['final_url']:
            try: record['final_url'] = page.url
            except Exception: pass
        page.close()


def request_attempt(session, url, timeout_s):
    record = dict(url=url, method='requests_get', final_url='', http_status=None,
                  html_status='REQUEST_ERROR', screenshot_status='NOT_AVAILABLE',
                  elapsed_s=0, error='', text_chars=0)
    start = time.perf_counter()
    try:
        with session.get(url, timeout=(min(7, timeout_s), timeout_s),
                         allow_redirects=True, stream=True) as response:
            record['final_url'], record['http_status'] = response.url, response.status_code
            if response.status_code in (403, 429):
                record['html_status'] = f'HTTP_{response.status_code}_BLOCKED'
                return None, record
            if response.status_code >= 400:
                record['html_status'] = f'HTTP_{response.status_code}'
                return None, record
            content_type = response.headers.get('content-type', '').lower()
            if content_type and not any(v in content_type for v in ('text/html', 'application/xhtml')):
                record['html_status'] = 'NON_HTML_CONTENT'
                return None, record
            data = bytearray()
            for chunk in response.iter_content(chunk_size=16384):
                data.extend(chunk[:max(0, 1_000_000 - len(data))])
                if len(data) >= 1_000_000:
                    break
            html = bytes(data).decode(response.encoding or 'utf-8', errors='replace')
            ok, status, chars = page_quality(html)
            record['html_status'], record['text_chars'] = status, chars
            return (html if ok else None), record
    except requests.RequestException as exc:
        record['error'] = f'{type(exc).__name__}: {str(exc)[:260]}'
        return None, record
    finally:
        record['elapsed_s'] = round(time.perf_counter() - start, 2)


def capture_both(browser, session, url, html_path, image_path, timeout_ms=25000,
                 max_attempts=3, request_timeout=12, requests_enabled=True):
    """Browser: stable DOM + viewport snapshot; GET fallback for missing HTML.

    Never fabricate successful captures; HTTP blocks/challenges remain unavailable.
    Do not pair browser image with HTML from a different final page.
    """
    attempts = []
    html, screenshot = None, None
    html_info, image_info = None, None
    candidate = normalize_input_url(url)
    stopped_block = False
    if browser is not None:
        for mode in ('domcontentloaded', 'commit')[:max_attempts]:
            ctx = browser.new_context(viewport={'width':1440, 'height':900},
                                      device_scale_factor=1, user_agent=CRAWL_USER_AGENT,
                                      accept_downloads=False, service_workers='block',
                                      ignore_https_errors=True)
            try:
                temp = image_path.parent / (image_path.stem + '_candidate.png')
                b_html, b_shot, info = browser_attempt(ctx, candidate, mode, timeout_ms, temp)
                attempts.append(info)
                if info['html_status'] in CAPTURE_BLOCKED:
                    stopped_block = True
                    break
                if b_html is not None:
                    html, html_info = b_html, info
                if b_shot is not None:
                    b_shot.replace(image_path)
                    screenshot, image_info = image_path, info
                if html is not None and screenshot is not None:
                    break
            finally:
                ctx.close()
    if requests_enabled and html is None and not stopped_block and len(attempts) < max_attempts:
        req_html, info = request_attempt(session, candidate, request_timeout)
        attempts.append(info)
        if info['html_status'] in CAPTURE_BLOCKED:
            stopped_block = True
        if req_html is not None:
            # If browser produced screenshot, GET HTML must correspond to SAME final URL.
            if image_info is None or normalize_input_url(info['final_url']) == normalize_input_url(image_info['final_url']):
                html, html_info = req_html, info
            else:
                info['html_status'] = 'CROSS_MODAL_DIFFERENT_FINAL_URL'
    if html is not None:
        html_path.write_text(html, encoding='utf-8', errors='replace')
    return dict(html=html, screenshot=screenshot, html_info=html_info,
                screenshot_info=image_info, attempts=attempts,
                stopped_on_access_control=stopped_block)


# ============================================================


# -------------------------------------------------------------
# Evaluation + saving: URL fallback is the SAME trained model,
# NOT an M1/M2 ensemble and NOT a fabricated HTML/image value.
# -------------------------------------------------------------
RESULT_COLUMNS = [
    "id", "url", "true_label", "final_url", "http_status",
    "html_status", "screenshot_status", "html_final_url", "image_final_url",
    "cross_modal_same_page", "html_file", "screenshot_file", "attempts",
    "mode", "phishing_probability", "threshold", "prediction", "correct",
    "error", "crawl_notes",
]


def verdict_metrics(rows):
    valid = [r for r in rows if r.get("prediction") in ("PHISHING", "BENIGN")]
    tp = sum(r["prediction"] == "PHISHING" and r["true_label"] == "PHISHING" for r in valid)
    tn = sum(r["prediction"] == "BENIGN" and r["true_label"] == "BENIGN" for r in valid)
    fp = sum(r["prediction"] == "PHISHING" and r["true_label"] == "BENIGN" for r in valid)
    fn = sum(r["prediction"] == "BENIGN" and r["true_label"] == "PHISHING" for r in valid)
    div = lambda n, d: n / d if d else None
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    return {
        "total": len(rows), "evaluated": len(valid), "unavailable": len(rows) - len(valid),
        "accuracy": div(tp + tn, len(valid)),
        "benign_recall": div(tn, tn + fp),
        "false_positive_rate": div(fp, fp + tn),
        "precision": precision, "recall": recall, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def save_csv(rows, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = row.copy()
            if isinstance(out.get("crawl_notes"), (list, dict)):
                out["crawl_notes"] = json.dumps(out["crawl_notes"], ensure_ascii=False)
            writer.writerow(out)


def same_page(u1, u2):
    if not u1 or not u2:
        return False
    a, b = urlsplit(u1), urlsplit(u2)
    return (a.scheme.lower() == b.scheme.lower() and
            (a.hostname or "").lower() == (b.hostname or "").lower() and
            (a.path or "/") == (b.path or "/") and a.query == b.query)


def status_from_attempts(attempts, kind):
    if not attempts:
        return "NOT_CAPTURED"
    statuses = [rec.get("html_status" if kind == "html" else "screenshot_status")
                for rec in attempts if rec]
    # Do not lose a real 404/403 signal because another attempt timed out.
    for status in statuses:
        if status and (status.startswith("HTTP_") or status in ("BOT_CHALLENGE", "ERROR_PAGE")):
            return status
    return statuses[-1] if statuses else "NOT_CAPTURED"


def run(args):
    out = args.out.resolve()
    html_dir, screenshot_dir, detail_dir = (out / "html", out / "screenshots", out / "outputs")
    for d in (html_dir, screenshot_dir, detail_dir):
        d.mkdir(parents=True, exist_ok=True)
    detector = None if args.crawl_only else load_custom_cnn_detector(args.models, args.device)
    if detector:
        print("Using U-PIG CUSTOM CNN + relational graph from app.upig_model (same as FastAPI).")
    total = len(TEST_URLS)
    chosen = set(range(1, min(args.limit, total) + 1))
    if args.only:
        try:
            chosen = {int(x.strip()) for x in args.only.split(",") if x.strip()}
        except ValueError as exc:
            raise ValueError("--only requires integer indices, e.g. 1,5,16") from exc
        if not chosen or not chosen.issubset(set(range(1, total + 1))):
            raise ValueError(f"--only accepts indices 1..{total}")
    csv_path = out / "results.csv"
    previous = {}
    if args.resume and csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            previous = {int(r["id"]): r for r in csv.DictReader(f)
                        if r.get("id", "").isdigit()
                        and 1 <= int(r["id"]) <= len(TEST_URLS)
                        and r.get("url") == TEST_URLS[int(r["id"]) - 1]}
    # Preserve results of other --only selections when --resume is enabled.
    rows_by_id = dict(previous) if args.resume else {}
    rows = [rows_by_id[k] for k in sorted(rows_by_id)]
    with requests.Session() as session:
        session.headers.update({
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.8",
            "User-Agent": CRAWL_USER_AGENT,
        })
        with sync_playwright() as playwright:
            browser = None
            if not args.no_browser and not args.url_only:
                try:
                    browser = playwright.chromium.launch(headless=not args.show_browser)
                except Exception as e:
                    print("WARNING: Chromium unavailable; fallback to requests HTML only:", str(e)[:180])
            try:
                for index, url in enumerate(TEST_URLS, 1):
                    if index not in chosen:
                        continue
                    print(f"\n[{index:02d}/{len(TEST_URLS):02d}] {url} | reference label={TEST_LABELS[index - 1]}", flush=True)
                    html_path = html_dir / f"{index:02d}.html"
                    image_path = screenshot_dir / f"{index:02d}.png"
                    rec = {
                        "id": index, "url": url, "true_label": TEST_LABELS[index - 1],
                        "http_status": None, "html_status": "NOT_CAPTURED",
                        "screenshot_status": "NOT_CAPTURED", "attempts": 0,
                        "mode": None, "prediction": None, "correct": None, "crawl_notes": [],
                    }
                    old = previous.get(index)
                    html = None
                    image = None
                    if not args.url_only and old and old.get("url") == url:
                        try:
                            if old.get("html_file") and html_path.is_file():
                                candidate = html_path.read_text(encoding="utf-8", errors="replace")
                                if page_quality(candidate)[0]:
                                    html = candidate
                            if old.get("screenshot_file") and image_path.is_file() and screenshot_quality(image_path)[0]:
                                image = image_path
                            if html is not None or image is not None:
                                rec["html_final_url"] = old.get("html_final_url", "")
                                rec["image_final_url"] = old.get("image_final_url", "")
                                rec["http_status"] = old.get("http_status")
                                rec["final_url"] = old.get("final_url", "")
                        except Exception as e:
                            rec["crawl_notes"].append("CACHE_READ_ERROR: " + repr(e))
                    crawl = None
                    if not args.url_only and (html is None or image is None):
                        crawl = capture_both(
                            browser, session, url, html_path, image_path,
                            timeout_ms=args.timeout,
                            max_attempts=args.max_attempts,
                            request_timeout=args.requests_timeout,
                            requests_enabled=not args.no_requests and not args.url_only,
                        )
                        attempts = crawl.get("attempts", [])
                        rec["attempts"] = len(attempts)
                        rec["crawl_notes"] = attempts
                        info = crawl.get("html_info") or crawl.get("screenshot_info") or (attempts[-1] if attempts else {})
                        rec["http_status"] = info.get("http_status")
                        rec["final_url"] = info.get("final_url", "")
                        if html is None:
                            html = crawl.get("html")
                            if html is not None:
                                rec["html_final_url"] = (crawl.get("html_info") or {}).get("final_url", "")
                        if image is None:
                            image = crawl.get("screenshot")
                            if image is not None:
                                rec["image_final_url"] = (crawl.get("screenshot_info") or {}).get("final_url", "")
                        rec["html_status"] = "CAPTURED" if html is not None else status_from_attempts(attempts, "html")
                        rec["screenshot_status"] = "CAPTURED" if image is not None else status_from_attempts(attempts, "image")
                    else:
                        if html is not None:
                            rec["html_status"] = "CACHED"
                        if image is not None:
                            rec["screenshot_status"] = "CACHED"
                    if html is not None:
                        html_path.write_text(html, encoding="utf-8", errors="replace")
                        rec["html_file"] = str(html_path.relative_to(out))
                    if image is not None:
                        rec["screenshot_file"] = str(image.relative_to(out))
                    # Never combine a screenshot from a DIFFERENT landing page.
                    if html is not None and image is not None:
                        a = rec.get("html_final_url", "")
                        b = rec.get("image_final_url", "")
                        if a and b:
                            match = same_page(a, b)
                            rec["cross_modal_same_page"] = match
                            if not match:
                                rec["crawl_notes"] = {"attempt_history": rec["crawl_notes"],
                                                      "warning": "CROSS_MODAL_DIFFERENT_FINAL_URL"}
                                # Keep HTML (parsed page), remove inconsistent image.
                                image = None
                                rec["screenshot_file"] = None
                                rec["screenshot_status"] = "DIFFERENT_FINAL_URL_SKIPPED"
                        else:
                            rec["cross_modal_same_page"] = None
                    try:
                        if detector:
                            # The entered URL is used exactly as in training of URL features.
                            # A redirected URL is recorded, but NOT silently substituted.
                            result = detector.predict(url, html, image)
                            rec.update(result)
                            rec["correct"] = result["prediction"] == TEST_LABELS[index - 1]
                    except Exception as e:
                        rec["error"] = f"{type(e).__name__}: {str(e)[:350]}"
                        print("  ERROR INFERENCE:", rec["error"], flush=True)
                        # A broken optional modality should NOT stop URL-only scoring.
                        if detector and (html is not None or image is not None):
                            try:
                                result = detector.predict(url, None, None)
                                rec.update(result)
                                rec["correct"] = result["prediction"] == TEST_LABELS[index - 1]
                                rec["error"] += " | fallback URL_ONLY due to preprocessing error"
                            except Exception as e2:
                                rec["error"] += " | URL_ONLY_ERROR: " + repr(e2)
                    if rec["http_status"] is not None:
                        print(f"  HTTP status: {rec['http_status']}")
                    print(f"  Crawl: HTML={rec['html_status']} | Image={rec['screenshot_status']} "
                          f"| attempts={rec['attempts']}", flush=True)
                    if crawl is not None:
                        for attempt in crawl.get("attempts", []):
                            if attempt.get("error"):
                                print("  Crawl error:", attempt["error"], flush=True)
                    if rec.get("prediction"):
                        print(f"  U-PIG: {rec['prediction']} | p_phishing={rec['phishing_probability']:.5f} "
                              f"| mode={rec['mode']} | threshold={rec['threshold']:.2f} "
                              f"| correct={rec['correct']}", flush=True)
                    # Full attempt history, including HTTP 404/403/429 and timeouts.
                    (detail_dir / f"{index:02d}.json").write_text(
                        json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                    rows_by_id[index] = rec
                    rows = [rows_by_id[k] for k in sorted(rows_by_id)]
                    save_csv(rows, csv_path)  # atomic per-URL checkpoint (re-runnable)
            finally:
                if browser is not None:
                    browser.close()
    summary = {
        "total_urls_selected": len(chosen),
        "total_results_in_output": len(rows),
        "note": "16 BENIGN labels are user-supplied reference labels, NOT independently verified website safety",
        "architecture": "U-PIG CustomPhishingVisualCNN + Transformer + typed relational graph" if detector else None,
        "checkpoint_epoch": detector.epoch if detector else None,
        "overall": verdict_metrics(rows),
        "by_mode": {m: verdict_metrics([r for r in rows if r.get("mode") == m]) for m in MODES},
        "mode_counts": dict(Counter(r.get("mode") or "UNAVAILABLE" for r in rows)),
        "http_status_counts": dict(Counter(str(r.get("http_status") or "N/A") for r in rows)),
        "html_status_counts": dict(Counter(r.get("html_status") for r in rows)),
        "screenshot_status_counts": dict(Counter(r.get("screenshot_status") for r in rows)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 75)
    print(f"U-PIG Custom CNN - {len(TEST_URLS)} URLs - FINAL SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("CSV:", csv_path)
    print("Detailed crawl logs:", detail_dir)
    print("=" * 75)


def cli():
    parser = argparse.ArgumentParser(description="U-PIG Custom CNN: live URL+HTML+screenshot evaluation on 16 URLs")
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=len(TEST_URLS))
    parser.add_argument("--only", default="", help="Comma-separated URL indices, e.g. 1,2,16")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--url-only", action="store_true", help="Skip network crawling; predict using URL only")
    parser.add_argument("--timeout", type=int, default=25000)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--requests-timeout", type=int, default=12)
    parser.add_argument("--no-requests", action="store_true")
    parser.add_argument("--no-browser", action="store_true", help="HTML via GET only; screenshot unavailable")
    parser.add_argument("--show-browser", action="store_true")
    parser.add_argument("--crawl-only", action="store_true", help="Only collect HTML/screenshots")
    parser.add_argument("--resume", action="store_true", help="Reuse previously captured valid HTML/screenshots")
    args = parser.parse_args()
    if args.limit < 1 or args.max_attempts < 1 or args.timeout < 1 or args.requests_timeout < 1:
        parser.error("--limit, --max-attempts, --timeout and --requests-timeout must be positive")
    run(args)


if __name__ == "__main__":
    cli()

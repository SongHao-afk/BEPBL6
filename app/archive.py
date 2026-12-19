"""Keeps a copy of every finished scan in a Google Drive folder: one sub-folder per scan with ``data.txt``
(the detection result) and ``screenshot.jpg`` (when the crawler captured one).

Drive is reached through a small Google Apps Script web app that the Drive folder's owner deploys once
(``tools/drive_archive.gs``): it receives one JSON POST per scan and creates the folder and its files with the
owner's own Drive access, so this backend holds no Google credentials, only the web app's URL and a shared token
(``DRIVE_ARCHIVE_URL``, ``DRIVE_ARCHIVE_TOKEN``). Uploads run on their own worker thread and never delay or fail a
scan; a failed upload is logged and dropped.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests

from .config import Settings

log = logging.getLogger(__name__)
MAX_WAITING = 50                      # uploads waiting for the worker; newer scans are skipped beyond this
MAX_SCREENSHOT_BYTES = 8 * 1024 * 1024


def folder_name(job_id: str, url: str, result: dict, now: datetime | None = None) -> str:
    """20261219_114502_example.com_PHISHING_1a2b3c4d: sorts by time, readable, unique."""
    host = re.sub(r"[^a-z0-9.-]", "_", (urlsplit(url).hostname or "unknown").lower())[:60]
    label = result.get("prediction") if result.get("prediction") in ("PHISHING", "BENIGN") else "UNKNOWN"
    return f"{(now or datetime.now(timezone.utc)).strftime('%Y%m%d_%H%M%S')}_{host}_{label}_{job_id[:8]}"


def _line(label: str, value) -> str | None:
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    return f"{label}: {' '.join(str(value).split())}"          # one line each, whatever the page put in it


def data_text(job_id: str, url: str, result: dict, explanation: dict | None = None,
              now: datetime | None = None) -> str:
    """The detection data as readable lines, then the full result as JSON (without the bulky XAI arrays)."""
    brand = result.get("brand_analysis") if isinstance(result.get("brand_analysis"), dict) else {}
    bkb = brand.get("bkb") if isinstance(brand.get("bkb"), dict) else {}
    used = result.get("features_used") if isinstance(result.get("features_used"), dict) else {}
    lines = [
        _line("scan_id", job_id),
        _line("scanned_at_utc", (now or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S")),
        _line("url", url),
        _line("final_url", result.get("final_url")),
        "",
        "[detection]",
        _line("prediction", result.get("prediction")),
        _line("phishing_probability", result.get("phishing_probability")),
        _line("threshold", result.get("threshold")),
        _line("model", result.get("model") or result.get("architecture")),
        _line("inputs_used", [name for name, on in used.items() if on]),
        _line("html_status", result.get("html_status")),
        _line("screenshot_status", result.get("screenshot_status")),
        _line("http_status", result.get("http_status")),
        "",
        "[brand]",
        _line("brand_provider", brand.get("provider")),
        _line("brand_status", brand.get("status")),
        _line("brand_scope", brand.get("scope")),
        _line("site_host", brand.get("site_host")),
        _line("site_name", brand.get("site_name")),
        _line("brand_candidates", [c.get("name") for c in brand.get("candidates") or [] if isinstance(c, dict)]),
        _line("identity_verified", brand.get("identity_verified")),
        _line("classification_reason", bkb.get("classification_reason")),
        _line("brand_name", brand.get("brand_name")),
        _line("organization", brand.get("organization")),
        _line("aliases", brand.get("aliases")),
        _line("official_domains", brand.get("official_domains")),
        _line("registered_domain", brand.get("registered_domain")),
        _line("domain_in_official_list", brand.get("domain_in_official_list")),
        _line("bkb_status", bkb.get("status")),
        _line("bkb_brand_id", bkb.get("brand_id")),
        _line("bkb_brand_name", bkb.get("brand_name")),
        _line("bkb_matched_by", bkb.get("matched_by")),
        _line("bkb_proposal_id", bkb.get("proposal_id")),
    ]
    if explanation:
        lines += ["", "[explanation]", _line("headline", explanation.get("headline")),
                  _line("summary", explanation.get("summary"))]
        for key in ("reasons", "facts"):
            lines += [_line(key[:-1], f"{e.get('title')}" + (f" | {e['seen']}" if e.get("seen") else ""))
                      for e in explanation.get(key) or [] if isinstance(e, dict)]
        lines += [_line("advice", item) for item in explanation.get("advice") or []]
    slim = {k: v for k, v in result.items() if k != "xai"}
    if isinstance(slim.get("brand_analysis"), dict):          # logos are images inside the JSON: not text data
        slim["brand_analysis"] = {k: v for k, v in slim["brand_analysis"].items() if k != "logos"}
    text = "\n".join(line for line in lines if line is not None)
    return text + "\n\n[result_json]\n" + json.dumps(slim, ensure_ascii=False, indent=1, default=str) + "\n"


class DriveArchive:
    def __init__(self, config: Settings, session=None):
        url = (config.drive_archive_url or "").strip()
        parts = urlsplit(url)
        if url and not (parts.scheme == "https" and parts.hostname and not parts.username):
            log.warning("DRIVE_ARCHIVE_URL is not an https URL; scans are not archived")
            url = ""
        self.url = url
        self.token = config.drive_archive_token
        self.timeout = config.drive_archive_timeout_seconds
        self._session = session
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upig_archive") if url else None
        self._waiting = 0
        self._lock = threading.Lock()
        self.saved = 0
        self.failed = 0
        self.last_error: str | None = None

    def available(self) -> bool:
        return bool(self.url)

    def stats(self) -> dict:
        return {"enabled": self.available(), "saved": self.saved, "failed": self.failed, "last_error": self.last_error}

    def submit(self, job_id: str, url: str, result: dict, screenshot: bytes | None = None,
               explanation: dict | None = None):
        """Queue one finished scan. Returns at once; never raises."""
        if not self._executor or not isinstance(result, dict):
            return
        try:
            now = datetime.now(timezone.utc)
            payload = {"token": self.token, "folder": folder_name(job_id, url, result, now), "files": [
                {"name": "data.txt", "mime": "text/plain", "text": data_text(job_id, url, result, explanation, now)}]}
            if screenshot and len(screenshot) <= MAX_SCREENSHOT_BYTES:
                payload["files"].append({"name": "screenshot.jpg", "mime": "image/jpeg",
                                         "base64": base64.b64encode(screenshot).decode()})
            with self._lock:
                if self._waiting >= MAX_WAITING:
                    self.failed += 1
                    self.last_error = "too many uploads waiting"
                    return
                self._waiting += 1
            self._executor.submit(self._upload, payload)
        except Exception as exc:          # the archive must never break a scan
            log.warning("Scan %s was not archived (%s)", job_id, type(exc).__name__)

    def _upload(self, payload: dict):
        try:
            post = (self._session or requests).post
            # Apps Script answers a POST with a redirect to the result; requests follows it.
            response = post(self.url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            answer = response.json()
            if not isinstance(answer, dict) or answer.get("ok") is not True:
                raise ValueError(str(answer.get("error") if isinstance(answer, dict) else "unexpected answer")[:120])
            with self._lock:
                self.saved += 1
            log.info("Scan archived to Drive: %s", payload["folder"])
        except Exception as exc:
            # Exception text can hold the web app URL: keep only its type, and the script's own short message.
            reason = f"{type(exc).__name__}" + (f": {exc}" if isinstance(exc, ValueError) else "")
            with self._lock:
                self.failed += 1
                self.last_error = reason
            log.warning("Drive archive failed for %s (%s)", payload["folder"], reason)
        finally:
            with self._lock:
                self._waiting -= 1

    def close(self):
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

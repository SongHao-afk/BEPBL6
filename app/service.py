"""U-PIG singleton model, with one-time checkpoint loading and serialized inference."""
from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path

from .config import Settings
from .brand_lookup import BrandLookupClient

log = logging.getLogger(__name__)
REQUIRED_FILES = (
    "upig_phase1_best.pt",
    "upig_phase2_best.pt",
    "decision_thresholds_from_val.json",
)


class UPIGService:
    def __init__(self, config: Settings):
        self.config = config
        self.model = None
        self.model_error: str | None = None
        self._lock = threading.Lock()
        self.brand_lookup = BrandLookupClient(config)

    def initialize(self):
        missing = [name for name in REQUIRED_FILES if not (self.config.models_dir / name).is_file()]
        if missing:
            self.model_error = "Missing checkpoint files: " + ", ".join(missing)
            log.warning("Model unavailable: %s", self.model_error)
            return
        try:
            import torch
            from .upig_model import UPIGDetector

            device = self.config.device.lower()
            if device not in {"auto", "cpu", "cuda"}:
                raise ValueError("UPIG_DEVICE must be auto, cpu or cuda")
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested, but no compatible GPU is available")
            selected = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                                    or device == "cuda" else "cpu")
            self.model = UPIGDetector(self.config.models_dir, selected)
            self.model_error = None
        except Exception as exc:
            self.model_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            log.exception("Unable to load U-PIG checkpoints")
            self.model = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def metadata(self):
        if not self.ready:
            return {"ready": False, "error": self.model_error, "required_files": REQUIRED_FILES}
        return {
            "ready": True,
            "architecture": "U-PIG v3 (URL Transformer + HTML Byte CNN + Custom Visual CNN + typed graph)",
            "epoch": self.model.epoch,
            "device": str(self.model.device),
            "thresholds": dict(self.model.thresholds),
            "labels": ["BENIGN", "PHISHING"],
        }

    def _predict(self, url: str, html: str | None, image: Path | None):
        if not self.ready:
            raise RuntimeError("U-PIG model is not loaded")
        with self._lock:
            return self.model.predict(url, html, image)

    @staticmethod
    def _result(url: str, raw: dict, elapsed_ms: int, crawl: dict | None = None,
                warning: str | None = None):
        mode = raw["mode"]
        features_used = {
            "url": True,
            "html": mode in ("url_html", "full"),
            "screenshot": mode in ("url_image", "full"),
        }
        result = {
            "url": url,
            "prediction": raw["prediction"],
            "phishing_probability": round(float(raw["phishing_probability"]), 8),
            "threshold": float(raw["threshold"]),
            "mode": mode,
            "features_used": features_used,
            "elapsed_ms": elapsed_ms,
            "final_url": (crawl or {}).get("final_url"),
            "http_status": (crawl or {}).get("http_status"),
            "html_status": (crawl or {}).get("html_status", "NOT_REQUESTED"),
            "screenshot_status": (crawl or {}).get("screenshot_status", "NOT_REQUESTED"),
            "crawl_attempts": (crawl or {}).get("attempts", 0),
            "warning": warning or (crawl or {}).get("crawl_warning"),
        }
        return result

    def predict_url_only(self, url: str):
        started = time.perf_counter()
        prediction = self._predict(url, None, None)
        result = self._result(url, prediction, int((time.perf_counter() - started) * 1000))
        return self._attach_brand_analysis(result, url)

    def _attach_brand_analysis(self, result: dict, url: str):
        result['brand_analysis'] = None
        if (not self.config.brand_lookup_enabled
                or not self.config.brand_lookup_base_url.strip()
                or not self.config.brand_lookup_api_path.strip()):
            return result
        try:
            log.info('U-PIG prediction is %s; starting optional Brand Lookup', result.get('prediction'))
            result['brand_analysis'] = self.brand_lookup.lookup(url)
        except Exception as exc:
            log.warning('Brand enrichment unavailable (%s)', type(exc).__name__)
            result['brand_analysis'] = {'status': 'UNAVAILABLE'}
        return result

    def scan_url(self, url: str):
        """Runs in a single background worker thread. Untrusted HTML never persists."""
        started = time.perf_counter()
        crawl = None
        warning = None
        with tempfile.TemporaryDirectory(prefix="upig_scan_") as folder:
            try:
                # Lazy import allows API health/docs to work even without ML dependencies.
                from .safe_crawler import capture_public

                crawl = capture_public(
                    url, Path(folder),
                    enable_browser=self.config.enable_browser,
                    enable_requests=self.config.enable_requests,
                    timeout_ms=self.config.navigation_timeout_ms,
                    requests_timeout_s=self.config.requests_timeout_s,
                )
            except Exception as exc:
                log.warning("Crawl failed; using URL-only scoring: %s", type(exc).__name__)
                warning = "Website capture failed; used URL-only inference"
                crawl = {"html": None, "screenshot": None, "html_status": "CRAWL_ERROR",
                         "screenshot_status": "CRAWL_ERROR", "attempts": 0}
            try:
                result = self._predict(url, crawl.get("html"), crawl.get("screenshot"))
            except Exception as exc:
                if not (crawl.get("html") or crawl.get("screenshot")):
                    raise
                log.warning("Multimodal inference failed; retrying URL-only: %s", type(exc).__name__)
                result = self._predict(url, None, None)
                warning = "Multimodal preprocessing/inference failed; used URL-only scoring"
            result = self._result(url, result, int((time.perf_counter() - started) * 1000), crawl, warning)
        return self._attach_brand_analysis(result, url)

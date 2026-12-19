"""U-PIG singleton model, with one-time checkpoint loading and serialized inference."""
from __future__ import annotations

import io
import logging
import tempfile
import threading
import time
from pathlib import Path

from .config import Settings
from .bkb import BKBStore
from .brand_analysis import BrandDiscovery, RemoteBrandDiscovery

log = logging.getLogger(__name__)
# One checkpoint carries weights, scalers and per-mode VAL thresholds. MODELS_DIR must hold ONE of these
# (same names as app.upig_model.CHECKPOINT_NAMES; repeated here so /health works without torch installed).
REQUIRED_FILES = ("upig_v7_htmlbiased_best.pt", "upig_v6_htmlfirst_best.pt", "upig_v8_htmlweighted_best.pt",
                  "upig_v5_xai_best.pt")
# Result key that carries the screenshot JPEG from scan_url to the job store; never sent as JSON.
SCREENSHOT_KEY = "_screenshot_jpeg"


def config_has_bkb(config: Settings) -> bool:
    return config.bkb_dir is not None


class UPIGService:
    def __init__(self, config: Settings):
        self.config = config
        self.model = None
        self.model_error: str | None = None
        self._lock = threading.Lock()
        self.bkb = BKBStore(config.bkb_dir)
        self.brand_discovery = BrandDiscovery(config.brand_discovery_dir, self.bkb)
        if config.brand_discovery_url.startswith(("http://", "https://")):
            self.brand_discovery = RemoteBrandDiscovery(config.brand_discovery_url, self.brand_discovery,
                                                        config.brand_discovery_timeout_seconds)

    def initialize(self):
        # The BKB index loads in a second; only a first run without index.json reads every brand folder.
        if config_has_bkb(self.config):
            threading.Thread(target=self.bkb.load, daemon=True, name="upig_bkb_load").start()
        if not any((self.config.models_dir / name).is_file() for name in REQUIRED_FILES):
            self.model_error = (f"Missing checkpoint in {self.config.models_dir}: expected one of "
                                + ", ".join(REQUIRED_FILES))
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
            log.exception("Unable to load the U-PIG checkpoint from %s", self.config.models_dir)
            self.model = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def metadata(self):
        if not self.ready:
            return {"ready": False, "error": self.model_error, "required_files": REQUIRED_FILES}
        return {
            "ready": True,
            "architecture": getattr(self.model, "description", None),
            "model_version": getattr(self.model, "model_version", None),
            "model_key": getattr(self.model, "model_key", None),
            "image_only_threshold": getattr(self.model, "image_only_threshold", None),
            "visual_caps": getattr(self.model, "visual_caps", None),
            "epoch": self.model.epoch,
            "device": str(self.model.device),
            "thresholds": dict(self.model.thresholds),
            "val_f1": dict(getattr(self.model, "val_f1", {}) or {}),
            "checkpoint_sha256": getattr(self.model, "checkpoint_sha256", None),
            "probability_calibrated": False,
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
            "phishing_logit": (round(float(raw["phishing_logit"]), 6)
                               if raw.get("phishing_logit") is not None else None),
            "threshold": float(raw["threshold"]),
            "mode": mode,
            "features_used": features_used,
            "elapsed_ms": elapsed_ms,
            "final_url": (crawl or {}).get("final_url"),
            "http_status": (crawl or {}).get("http_status"),
            "html_status": (crawl or {}).get("html_status", "NOT_REQUESTED"),
            "screenshot_status": (crawl or {}).get("screenshot_status", "NOT_REQUESTED"),
            "crawl_attempts": (crawl or {}).get("attempts", 0),
            "warning": warning or raw.get("warning") or (crawl or {}).get("crawl_warning"),
        }
        # v6, v7, v8 (absent for v5): what URL+HTML alone said, and how much the screenshot moved it.
        if raw.get("text_probability") is not None:
            result["text_probability"] = round(float(raw["text_probability"]), 8)
            result["text_threshold"] = float(raw["text_threshold"])
        if "screenshot_effect" in raw:
            effect = raw["screenshot_effect"]
            result["screenshot_effect"] = None if effect is None else {
                "adjustment_logit": round(float(effect["adjustment_logit"]), 6),
                "cap_logit": float(effect["cap_logit"]),
                "changed_label": bool(effect["changed_label"]),
                "image_only_probability": round(float(effect["image_only_probability"]), 8),
                "image_only_threshold": effect.get("image_only_threshold"),
            }
        return result

    def predict_url_only(self, url: str, explain: bool = False):
        started = time.perf_counter()
        prediction = self._predict(url, None, None)
        result = self._result(url, prediction, int((time.perf_counter() - started) * 1000))
        if explain:
            result["xai"] = self._explain(url, None, None)
        return self._attach_brand_analysis(result, url)

    def _explain(self, url: str, html: str | None, screenshot: Path | None) -> dict:
        """XAI on exactly the inputs that were scored. Never fails the request: errors are reported in the result."""
        if not hasattr(self.model, "explain"):
            return {"status": "UNSUPPORTED"}
        try:
            with self._lock:
                return self.model.explain(url, html, screenshot)
        except Exception as exc:
            log.exception("XAI explanation failed")
            return {"status": "FAILED", "error": f"{type(exc).__name__}: {str(exc)[:150]}"}

    def _attach_brand_analysis(self, result: dict, url: str, html: str | None = None):
        result["brand_analysis"] = None
        if not self.config.brand_discovery_enabled:
            return result
        try:
            result["brand_analysis"] = self.brand_discovery.analyze(url, html, result.get("final_url"))
        except Exception as exc:
            # Exceptions may contain untrusted page data or a private URL.
            log.warning("Brand_Discovery unavailable (%s)", type(exc).__name__)
            result["brand_analysis"] = {"provider": "brand_discovery", "status": "UNAVAILABLE"}
        return result

    def scan_url(self, url: str, explain: bool = False, brand: bool = True):
        """Runs in a single background worker thread. Untrusted HTML never persists.

        With ``explain`` the XAI runs inside the temporary folder, on the same HTML and screenshot that were scored.
        """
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
            html, screenshot = crawl.get("html"), crawl.get("screenshot")
            try:
                result = self._predict(url, html, screenshot)
            except Exception as exc:
                if not (html or screenshot):
                    raise
                log.warning("Multimodal inference failed; retrying URL-only: %s", type(exc).__name__)
                html = screenshot = None
                result = self._predict(url, None, None)
                warning = "Multimodal preprocessing/inference failed; used URL-only scoring"
            result = self._result(url, result, int((time.perf_counter() - started) * 1000), crawl, warning)
            if explain:
                result["xai"] = self._explain(url, html, screenshot)
            # The temporary folder is deleted on exit: keep a JPEG copy so the app can show what was captured.
            preview = self._screenshot_preview(crawl.get("screenshot"))
        if brand:
            result = self._attach_brand_analysis(result, url, crawl.get("html"))
        else:  # automatic scans: the client asks for the brand only when the user wants it
            result["brand_analysis"] = None
        if preview:
            result[SCREENSHOT_KEY] = preview
        return result

    @staticmethod
    def _screenshot_preview(path) -> bytes | None:
        """JPEG copy of the crawler's 1440x900 viewport screenshot, or None if there is none."""
        if not path:
            return None
        try:
            from PIL import Image

            with Image.open(path) as im:
                rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=80, optimize=True)
            return buf.getvalue()
        except Exception as exc:
            log.warning("Screenshot preview unavailable: %s", type(exc).__name__)
            return None

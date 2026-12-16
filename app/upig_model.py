"""U-PIG inference for the API (v7-HTMLBIASED by default; v6, v8 and v5 loadable), plus the public-page
capture rules used by safe_crawler.

The network, its preprocessing and the checkpoint rules come from the training notebooks, copied verbatim:
    app/upig_v6_xai.py  <- cell 3 of upig_v6_htmlfirst_train.ipynb (screenshot -> 1440x900 viewport -> 256x160)
    app/upig_v7_xai.py  <- cell 3 of upig_v7_htmlbiased_train.ipynb   (same URL/HTML/screenshot input as v6)
    app/upig_v8_xai.py  <- cell 3 of upig_v8_htmlweighted_train.ipynb (same URL/HTML/screenshot input as v6)
    app/upig_v5_xai.py  <- cell 3 of trainkientrucmoicoxai.ipynb   (screenshot -> white letterbox 192x192)

Model folders (``MODELS_DIR``, default ``models/xaiv7``). The detector picks the version from the checkpoint
file it finds in that folder:
    models/xaiv6/upig_v6_htmlfirst_best.pt   U-PIG v6-HTMLFIRST
    models/xaiv7/upig_v7_htmlbiased_best.pt  U-PIG v7-HTMLBIASED (default)
    models/xaiv8/upig_v8_htmlweighted_best.pt  U-PIG v8-HTMLWEIGHTED
    models/xaiv5/upig_v5_xai_best.pt         U-PIG v5-XAI
    models/xaiv3/                            old v3 phase1/phase2 files, kept for reference only (no loader)
Each folder may also hold thresholds_from_val.json, a copy of the checkpoint thresholds, checked for equality.

Load ONLY a checkpoint produced by your own training run.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import numpy as np
import torch
from bs4 import BeautifulSoup
from PIL import Image

from . import upig_v5_xai as M5
from . import upig_v6_xai as M6
from . import upig_v7_xai as M7
from . import upig_v8_xai as M8
from .evidence import ground_evidence

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "xaiv7"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLDS_NAME = "thresholds_from_val.json"
MODES = ("url", "url_html", "url_image", "full")
assert all(tuple(M.MODES) == MODES for M in (M5, M6, M7, M8))


@dataclass(frozen=True)
class ModelSpec:
    key: str
    module: ModuleType
    checkpoint: str
    description: str
    notebook: str


SPECS = (
    ModelSpec("v7", M7, "upig_v7_htmlbiased_best.pt",
              "U-PIG v7-HTMLBIASED (URL+HTML lead with a calibrated temperature; a MobileNetV3 screenshot branch "
              "trained on held-out TRAIN domains always adds a bounded adjustment)",
              "upig_v7_htmlbiased_train.ipynb (output folder upig_v7_htmlbiased/models/)"),
    ModelSpec("v6", M6, "upig_v6_htmlfirst_best.pt",
              "U-PIG v6-HTMLFIRST (URL+HTML decide; the screenshot adds a bounded adjustment whose cap "
              "was chosen on VAL; 4-node typed relational graph)",
              "upig_v6_htmlfirst_train.ipynb (output folder upig_v6_htmlfirst/models/)"),
    ModelSpec("v8", M8, "upig_v8_htmlweighted_best.pt",
              "U-PIG v8-HTMLWEIGHTED (calibrated URL+HTML logit plus the screenshot CNN's own calibrated vote, "
              "added with a fixed share and bounded)",
              "upig_v8_htmlweighted_train.ipynb (output folder upig_v8_htmlweighted/models/)"),
    ModelSpec("v5", M5, "upig_v5_xai_best.pt",
              "U-PIG v5-XAI (byte URL/HTML encoders + custom visual CNN + 4-node typed relational graph)",
              "trainkientrucmoicoxai.ipynb (output folder upig_v5_xai/models/)"),
)
CHECKPOINT_NAMES = tuple(spec.checkpoint for spec in SPECS)
CHECKPOINT_NAME = SPECS[0].checkpoint  # default (v7)
ARCHITECTURE = M7.ARCH_VERSION


def find_spec(models_dir: Path) -> ModelSpec | None:
    """The version whose checkpoint file is in ``models_dir`` (the default, v7, first if several are there)."""
    return next((spec for spec in SPECS if (Path(models_dir) / spec.checkpoint).is_file()), None)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _valid_thresholds(raw, source: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: thresholds must be a mapping")
    out = {}
    for mode in MODES:
        value = raw.get(mode)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < float(value) < 1:
            raise ValueError(f"{source}: invalid threshold for {mode}: {value!r}")
        out[mode] = float(value)
    return out


def _valid_scalers(raw, module: ModuleType) -> dict[str, np.ndarray]:
    sizes = {"url": len(module.URL_NUMERIC_NAMES), "html": len(module.HTML_KEYS)}
    out = {}
    for prefix, size in sizes.items():
        mean = np.asarray(raw[f"{prefix}_mean"], dtype=np.float32)
        scale = np.asarray(raw[f"{prefix}_scale"], dtype=np.float32)
        if mean.shape != (size,) or scale.shape != (size,):
            raise ValueError(f"Scaler {prefix} has shape {mean.shape}/{scale.shape}, expected ({size},)")
        if not (np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError(f"Scaler {prefix} contains non-finite or non-positive values")
        out[f"{prefix}_mean"], out[f"{prefix}_scale"] = mean, scale
    return out


class UPIGDetector:
    """U-PIG detector: 4-node typed graph (HOST, PATH, HTML, IMAGE) with relational readout.

    ``predict`` keeps the result keys of the previous backend (mode, phishing_probability, threshold,
    prediction, phishing_logit, available_modalities). v6, v7 and v8 add ``text_probability`` (URL+HTML
    alone) and ``screenshot_effect`` (how far the screenshot moved the logit, and the CNN's own opinion).
    """

    def __init__(self, models_dir: Path, device: torch.device = DEVICE):
        self.device = torch.device(device)
        models_dir = Path(models_dir)
        spec = find_spec(models_dir)
        if spec is None:
            raise FileNotFoundError(
                f"No checkpoint in {models_dir}. Expected one of: {', '.join(CHECKPOINT_NAMES)} "
                f"(v7: copy upig_v7_htmlbiased/models/{SPECS[0].checkpoint} from the Kaggle output of "
                "upig_v7_htmlbiased_train into models/xaiv7/)."
            )
        self.spec = spec
        self.M = M = spec.module
        path = models_dir / spec.checkpoint
        # weights_only=True: tensors and plain containers only, never pickled code.
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("architecture") != M.ARCH_VERSION:
            raise ValueError(f"{path.name} is not a {M.ARCH_VERSION} checkpoint "
                             f"(found {ckpt.get('architecture')!r})")
        self.hparams = dict(ckpt["hparams"])
        self.scalers = _valid_scalers(ckpt["scalers"], M)
        self.thresholds = _valid_thresholds(ckpt["thresholds"], path.name)
        thresholds_file = models_dir / THRESHOLDS_NAME
        if thresholds_file.is_file():
            on_disk = _valid_thresholds(json.loads(thresholds_file.read_text(encoding="utf-8-sig")),
                                        THRESHOLDS_NAME)
            if any(abs(on_disk[m] - self.thresholds[m]) > 1e-9 for m in MODES):
                raise ValueError(f"{THRESHOLDS_NAME} does not match the thresholds stored in "
                                 f"{spec.checkpoint}; both files must come from the same training run")
        kwargs = dict(self.hparams)
        if "load_image_weights" in inspect.signature(M.UPIGXAI).parameters:
            kwargs["load_image_weights"] = False  # every weight comes from the checkpoint, never a download
        self.model = M.UPIGXAI(**kwargs)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device).eval()
        # v8 has no "epoch": its last stage is a calibration on VAL, nothing is trained there.
        self.epoch = int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None
        self.model_key = spec.key
        self.model_version = M.ARCH_VERSION
        self.description = spec.description
        self.models_dir = models_dir
        self.val_f1 = {k: float(v) for k, v in (ckpt.get("val_f1") or {}).items()}
        value = ckpt.get("image_only_threshold")
        self.image_only_threshold = float(value) if isinstance(value, (int, float)) and 0 < value < 1 else None
        self.visual_caps = ({k: float(self.hparams[k]) for k in ("visual_cap_html", "visual_cap_nohtml")}
                            if "visual_cap_html" in self.hparams else None)
        self.checkpoint_sha256 = _sha256(path)
        log.info("U-PIG %s loaded from %s | epoch=%s | device=%s | thresholds=%s | visual caps=%s",
                 spec.key, path, self.epoch, self.device, self.thresholds, self.visual_caps)

    def prepare_input(self, url: str, html: str | None, screenshot: Path | None):
        """Returns (batch, warning). An unreadable screenshot is dropped; URL and HTML are kept."""
        kwargs = dict(scalers=self.scalers, hparams=self.hparams, device=self.device)
        if isinstance(screenshot, (str, Path)) and not Path(screenshot).is_file():
            screenshot = None
        try:
            return self.M.prepare_local_batch(url, html=html, screenshot=screenshot, **kwargs), None
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            if screenshot is None:
                raise
            log.warning("Screenshot unreadable (%s); scoring without the IMAGE node", type(exc).__name__)
            batch = self.M.prepare_local_batch(url, html=html, screenshot=None, **kwargs)
            return batch, "Screenshot could not be read; scored without it"

    @torch.inference_mode()
    def predict(self, url: str, html: str | None, screenshot: Path | None, requested_mode: str = "full"):
        if requested_mode not in MODES:
            raise ValueError(f"requested_mode must be one of {MODES}")
        batch, warning = self.prepare_input(url, html, screenshot)
        mode = self.M.effective_mode(batch, requested_mode)
        has_html, has_image = self.M.MODES[mode]
        extra = {}
        if self.visual_caps is not None:  # v6, v7, v8: URL+HTML logit + bounded screenshot adjustment
            details = self.model(batch, mode, return_details=True)
            logit = float(details["logit"].float()[0])
            text_logit = float(details["text_logit"].float()[0])
            text_mode = "url_html" if has_html else "url"
            extra["text_probability"] = _sigmoid(text_logit)
            extra["text_threshold"] = self.thresholds[text_mode]
            extra["screenshot_effect"] = None
            if has_image:
                adjustment = float(details["visual_adjustment"].float()[0])
                cap = float(details["visual_cap"].float()[0])
                image_p = _sigmoid(float(self.model.image_logit(batch["image_tensor"]).float()[0]))
                extra["screenshot_effect"] = {
                    "adjustment_logit": adjustment,
                    "cap_logit": cap,
                    "changed_label": (_sigmoid(logit) >= self.thresholds[mode])
                                     != (extra["text_probability"] >= self.thresholds[text_mode]),
                    "image_only_probability": image_p,
                    "image_only_threshold": self.image_only_threshold,
                }
        else:
            logit = float(self.model(batch, mode).float()[0])
        prob = _sigmoid(logit)
        if not math.isfinite(logit) or not 0.0 <= prob <= 1.0:
            raise RuntimeError("Invalid output from U-PIG")
        threshold = self.thresholds[mode]
        return dict(mode=mode, phishing_logit=logit, phishing_probability=prob, threshold=threshold,
                    prediction="PHISHING" if prob >= threshold else "BENIGN",
                    available_modalities={"url": True, "html": has_html, "image": has_image},
                    warning=warning, **extra)

    def explain(self, url: str, html: str | None, screenshot: Path | None, requested_mode: str = "full",
                steps: int = 32) -> dict:
        """Full XAI of the training module (``explain_upig``) for one page, as a readable dict (``summarize_xai``).

        Exact node / relation Shapley, Integrated Gradients and signed Grad-CAM on the same inputs ``predict``
        scores. Needs gradients, so it must not run under ``torch.inference_mode`` (about 1-2 s on CPU).
        """
        if requested_mode not in MODES:
            raise ValueError(f"requested_mode must be one of {MODES}")
        batch, _ = self.prepare_input(url, html, screenshot)
        thresholds = dict(self.thresholds)
        if self.image_only_threshold is not None:
            thresholds["image_only"] = self.image_only_threshold
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="upig_xai_") as folder:
            self.M.explain_upig(self.model, batch, scalers=self.scalers, thresholds=thresholds, output_dir=folder,
                                requested_mode=requested_mode, steps=steps)
            # Read back the JSON files explain_upig wrote: plain JSON types only, finite numbers guaranteed.
            report = json.loads((Path(folder) / "xai_evidence.json").read_text(encoding="utf-8"))
            rag = json.loads((Path(folder) / "rag_input.json").read_text(encoding="utf-8"))
            with np.load(Path(folder) / "input_attributions.npz", allow_pickle=False) as z:
                attrs = {k: z[k] for k in z.files}
        signs = self._signs(batch, url, html, attrs, report["prediction"])
        summary = summarize_xai(report, rag, int((time.perf_counter() - started) * 1000))
        return {**summary, "signs": signs}

    def _signs(self, batch, url: str, html: str | None, attrs: dict, prediction: dict) -> dict:
        """Readable signs the model relied on (``app.evidence``). A failure here must not lose the rest of the XAI."""
        try:
            return ground_evidence(self.M, self.model, self.scalers, batch, url, html, attrs,
                                   prediction["effective_mode"], prediction["label"].upper())
        except Exception as exc:
            log.exception("Could not measure the readable signs")
            return {"status": "FAILED", "error": f"{type(exc).__name__}: {str(exc)[:150]}", "signs": []}


XAI_TOP_FEATURES = 10
XAI_TOP_REGIONS = 8


def _round(value, digits: int = 4):
    return None if value is None else round(float(value), digits)


def summarize_xai(report: dict, rag: dict | None = None, elapsed_ms: int | None = None) -> dict:
    """Readable view of ``xai_evidence.json`` (v5 to v8) plus the RAG query candidates, for API clients.

    Every score is in phishing-logit units: > 0 pushes toward PHISHING, < 0 toward BENIGN. Node / relation
    Shapley, readout terms and Integrated Gradients are separate views with different baselines; never add them.
    """
    ev = report.get("evidence", {})
    graph = ev.get("graph", {})
    pred = report.get("prediction", {})
    decision = ev.get("hierarchy")  # not in v5: URL+HTML decision first, then the bounded screenshot adjustment
    cam = ev.get("visual_gradcam") or {}
    mismatch = ev.get("direct_host_html_mismatch") or {}
    scalars = sorted(ev.get("scalar_features", []), key=lambda r: -abs(r["score"]))
    regions = sorted(ev.get("byte_regions", []), key=lambda r: -abs(r["score"]))

    def cam_side(side: str) -> dict:
        part = cam.get(side) or {}
        return {"max_activation": _round(part.get("max_activation")), "top_cells": part.get("top_cells", [])}

    notes = ["Scores are phishing-logit units: > 0 toward PHISHING, < 0 toward BENIGN.",
             "nodes/relations 'shapley', 'readout_term' and top_features 'ig' are separate views with different "
             "baselines: do not add them together.",
             "top_text_regions.text is text taken from the scanned page (untrusted), shown for inspection only."]
    if decision and decision.get("visual_cap_logit") == 0:
        notes.append("The screenshot cap is 0 for this mode, so the screenshot changes nothing here and Grad-CAM is "
                     "empty; the IMAGE node Shapley value only comes from coalitions without HTML. Read "
                     "decision.visual_adjustment_logit for the real screenshot effect.")
    return {
        "status": "OK",
        "schema_version": report.get("schema_version"),
        "elapsed_ms": elapsed_ms,
        "prediction": {"label": pred.get("label"), "probability": _round(pred.get("phishing_probability"), 8),
                       "logit": _round(pred.get("phishing_logit")), "threshold": pred.get("threshold"),
                       "mode": pred.get("effective_mode")},
        "bias": _round(graph.get("bias")),  # bias + all readout_term values = logit
        "decision": decision,
        "nodes": [{"node": n["node"], "shapley": _round(n["score"]),
                   "readout_term": _round(n.get("contextual_readout_score")),
                   "probability_without_node": _round(n.get("without_node_probability"), 6),
                   "direction": n["direction"]} for n in graph.get("nodes", [])],
        "relations": [{"relation": e["relation"], "shapley": _round(e["score"]),
                       "readout_term": _round(e.get("contextual_readout_score")),
                       "probability_without_relation": _round(e.get("without_edge_probability"), 6),
                       "direction": e["direction"]} for e in graph.get("edges", [])],
        "host_html_mismatch": {"observed": mismatch.get("observed_value"), "score": _round(mismatch.get("score"))},
        "top_features": [{"node": r.get("input_node"), "feature": r["feature"], "value": r.get("observed_value"),
                          "ig": _round(r["score"]), "direction": r["direction"]} for r in scalars[:XAI_TOP_FEATURES]],
        # every scalar feature (same order), used to build the evidence package for the RAG explanation
        "features": [{"node": r.get("input_node"), "feature": r["feature"], "value": r.get("observed_value"),
                      "ig": _round(r["score"]), "direction": r["direction"]} for r in scalars],
        "top_text_regions": [{"part": r.get("modality"),
                              "bytes": [r.get("start_encoded_byte"), r.get("end_encoded_byte_exclusive")],
                              "text": r.get("snippet_local_only"), "ig": _round(r["score"]),
                              "direction": r["direction"]} for r in regions[:XAI_TOP_REGIONS]],
        "gradcam": {"grid": cam.get("native_grid_shape"), "phishing": cam_side("phishing"),
                    "benign": cam_side("benign")},
        "retrieval_queries": [{"query": q["query"], "directions": q.get("directions", []),
                               "evidence_ids": q.get("evidence_ids", [])}
                              for q in (rag or {}).get("retrieval_queries", [])],
        "ig_quality_ok": report.get("diagnostics", {}).get("ig_quality_ok"),
        "graph_limitation": graph.get("limitation"),
        "notes": notes,
    }


# Capture-validation helpers from source (network fetch is in safe_crawler.py).
import hashlib
import time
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
import requests
from playwright.sync_api import TimeoutError as PlaywrightTimeout


# Crawl logic adapted from the supplied CrossPhire notebook. Model preprocessing
# is deliberately unchanged: M3 and M4 have their own training contracts.
import hashlib
from urllib.parse import urljoin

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



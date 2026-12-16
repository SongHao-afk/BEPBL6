"""UPIGDetector contract tests on tiny RANDOMLY INITIALIZED v5 to v8 checkpoints (outputs carry no meaning)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app import upig_v5_xai as M5
from app import upig_v6_xai as M6
from app.config import Settings
from app.service import REQUIRED_FILES
from app.upig_model import CHECKPOINT_NAME, CHECKPOINT_NAMES, MODEL_DIR, SPECS, THRESHOLDS_NAME, UPIGDetector

THRESHOLDS = {"url": 0.37, "url_html": 0.16, "url_image": 0.31, "full": 0.32}
HTML = ('<html><head><title>Sign in</title></head><body><form method="post" action="/x">'
        '<input type="text" name="u"/><input type="password" name="p"/></form>'
        '<p>Please sign in to your account to continue.</p></body></html>')
SPEC = {spec.key: spec for spec in SPECS}
KEYS = ["v6", "v7", "v8", "v5"]
BOUNDED = ["v6", "v7", "v8"]  # URL+HTML logit + bounded screenshot adjustment
HPARAMS = {
    "v6": dict(d=32, host_max=96, path_max=192, html_byte_max=1536, image_w=64, image_h=40, graph_layers=2,
               visual_cap_html=2.5, visual_cap_nohtml=5.0),
    "v7": dict(d=32, host_max=96, path_max=192, html_byte_max=1536, image_w=64, image_h=40, graph_layers=2,
               visual_cap_html=3.0, visual_cap_nohtml=5.0, image_encoder="mnv3_large", text_scale_html=0.6,
               text_scale_url=0.8),
    "v8": dict(d=32, host_max=96, path_max=192, html_byte_max=1536, image_w=64, image_h=40, graph_layers=2,
               visual_cap_html=3.0, visual_cap_nohtml=4.0, text_scale_html=0.5, text_scale_url=0.7,
               image_scale=0.65, image_bias=0.3, image_prior_logit=-0.2),
    "v5": dict(d=32, host_max=96, path_max=192, html_byte_max=1536, image_size=64, graph_layers=2),
}


def write_checkpoint(folder: Path, key: str = "v6", **overrides) -> Path:
    torch.manual_seed(0)
    spec = SPEC[key]
    M = spec.module
    hparams = dict(HPARAMS[key])
    model = M.UPIGXAI(**hparams)
    ckpt = {
        "architecture": M.ARCH_VERSION, "state_dict": model.state_dict(), "hparams": model.hparams, "epoch": 7,
        "thresholds": dict(THRESHOLDS), "val_f1": {k: 0.9 for k in THRESHOLDS},
        "scalers": {"url_mean": [0.0] * len(M.URL_NUMERIC_NAMES), "url_scale": [1.0] * len(M.URL_NUMERIC_NAMES),
                    "html_mean": [0.0] * len(M.HTML_KEYS), "html_scale": [1.0] * len(M.HTML_KEYS)},
    }
    if key in BOUNDED:
        ckpt["image_only_threshold"] = 0.23
    if key == "v8":
        del ckpt["epoch"]  # the real v8 checkpoint has none
    ckpt.update(overrides)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / spec.checkpoint
    torch.save(ckpt, path)
    return path


def screenshot(folder: Path) -> Path:
    rng = np.random.default_rng(0)
    path = folder / "shot.png"
    Image.fromarray(rng.integers(0, 255, (900, 1440, 3), dtype=np.uint8)).save(path)
    return path


@pytest.mark.parametrize("key", KEYS)
def test_modes_follow_available_inputs(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    assert det.model_key == key and det.epoch == (None if key == "v8" else 7) and det.thresholds == THRESHOLDS
    shot = screenshot(tmp_path)
    for html, image, mode in [(None, None, "url"), (HTML, None, "url_html"),
                              (None, shot, "url_image"), (HTML, shot, "full")]:
        out = det.predict("https://example.org/login", html, image)
        assert out["mode"] == mode
        assert out["threshold"] == THRESHOLDS[mode]
        assert 0.0 <= out["phishing_probability"] <= 1.0
        assert out["prediction"] == ("PHISHING" if out["phishing_probability"] >= out["threshold"] else "BENIGN")
        assert out["available_modalities"] == {"url": True, "html": mode in ("url_html", "full"),
                                               "image": mode in ("url_image", "full")}
        assert out["warning"] is None
        if key == "v5":
            assert "screenshot_effect" not in out and "text_probability" not in out


@pytest.mark.parametrize("key", BOUNDED)
def test_reports_text_decision_and_bounded_screenshot_effect(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    shot = screenshot(tmp_path)
    out = det.predict("https://example.org/login", HTML, shot)
    effect = out["screenshot_effect"]
    assert out["text_threshold"] == THRESHOLDS["url_html"]
    cap = HPARAMS[key]["visual_cap_html"]
    assert effect["cap_logit"] == cap and abs(effect["adjustment_logit"]) <= cap + 1e-6
    assert effect["image_only_threshold"] == 0.23 and 0.0 <= effect["image_only_probability"] <= 1.0
    # logit = URL+HTML logit + screenshot adjustment (the v6-v8 decomposition)
    text_logit = float(np.log(out["text_probability"] / (1 - out["text_probability"])))
    assert out["phishing_logit"] == pytest.approx(text_logit + effect["adjustment_logit"], abs=1e-4)
    assert det.predict("https://example.org/login", HTML, None)["screenshot_effect"] is None


def test_v6_cap_zero_means_screenshot_is_ignored_with_html(tmp_path):
    path = write_checkpoint(tmp_path, "v6")
    ckpt = torch.load(path, weights_only=True)
    ckpt["hparams"] = {**ckpt["hparams"], "visual_cap_html": 0.0}
    torch.save(ckpt, path)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    shot = screenshot(tmp_path)
    full, text_only = det.predict("https://example.org/login", HTML, shot), det.predict("https://example.org/login", HTML, None)
    assert full["mode"] == "full" and full["screenshot_effect"]["adjustment_logit"] == 0.0
    assert full["phishing_logit"] == pytest.approx(text_only["phishing_logit"], abs=1e-6)
    assert full["screenshot_effect"]["changed_label"] is False


@pytest.mark.parametrize("key", KEYS)
def test_prediction_matches_training_module(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    M = SPEC[key].module
    shot = screenshot(tmp_path)
    batch = M.prepare_local_batch("https://example.org/login", html=HTML, screenshot=shot,
                                  scalers=det.scalers, hparams=det.hparams)
    with torch.inference_mode():
        expected = float(det.model(batch, "full")[0])
    assert det.predict("https://example.org/login", HTML, shot)["phishing_logit"] == pytest.approx(expected, abs=1e-6)


def test_default_version_is_v7(tmp_path):
    assert Settings().models_dir.name == "xaiv7" == MODEL_DIR.name
    for key in KEYS:
        write_checkpoint(tmp_path, key)
    assert UPIGDetector(tmp_path, torch.device("cpu")).model_key == "v7"


def test_v6_is_preferred_when_both_checkpoints_exist(tmp_path):
    write_checkpoint(tmp_path, "v5")
    write_checkpoint(tmp_path, "v6")
    assert UPIGDetector(tmp_path, torch.device("cpu")).model_key == "v6"


@pytest.mark.parametrize("key", KEYS)
def test_unreadable_or_missing_screenshot_keeps_html(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    out = det.predict("https://example.org/login", HTML, broken)
    assert out["mode"] == "url_html" and out["warning"]
    assert det.predict("https://example.org/login", HTML, tmp_path / "missing.png")["mode"] == "url_html"


def test_missing_checkpoint(tmp_path):
    assert CHECKPOINT_NAME == "upig_v7_htmlbiased_best.pt" and "upig_v5_xai_best.pt" in CHECKPOINT_NAMES
    assert set(REQUIRED_FILES) == set(CHECKPOINT_NAMES)  # /health and the loader accept the same files
    with pytest.raises(FileNotFoundError, match=CHECKPOINT_NAME):
        UPIGDetector(tmp_path, torch.device("cpu"))


@pytest.mark.parametrize("key", KEYS)
def test_rejects_other_architecture(tmp_path, key):
    write_checkpoint(tmp_path, key, architecture="upig-v3-custom-cnn")
    with pytest.raises(ValueError, match=f"not a {SPEC[key].module.ARCH_VERSION} checkpoint"):
        UPIGDetector(tmp_path, torch.device("cpu"))


@pytest.mark.parametrize("bad", [{"url": 0.4}, {**THRESHOLDS, "full": 1.0}, {**THRESHOLDS, "url": True}])
def test_rejects_invalid_thresholds(tmp_path, bad):
    write_checkpoint(tmp_path, thresholds=bad)
    with pytest.raises(ValueError, match="threshold"):
        UPIGDetector(tmp_path, torch.device("cpu"))


def test_rejects_bad_scalers(tmp_path):
    write_checkpoint(tmp_path, scalers={"url_mean": [0.0] * 3, "url_scale": [1.0] * 3,
                                        "html_mean": [0.0] * len(M6.HTML_KEYS),
                                        "html_scale": [1.0] * len(M6.HTML_KEYS)})
    with pytest.raises(ValueError, match="Scaler url"):
        UPIGDetector(tmp_path, torch.device("cpu"))


def test_thresholds_file_must_match_checkpoint(tmp_path):
    write_checkpoint(tmp_path)
    (tmp_path / THRESHOLDS_NAME).write_text(json.dumps(THRESHOLDS), encoding="utf-8")
    UPIGDetector(tmp_path, torch.device("cpu"))  # identical copy is accepted
    (tmp_path / THRESHOLDS_NAME).write_text(json.dumps({**THRESHOLDS, "full": 0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="same training run"):
        UPIGDetector(tmp_path, torch.device("cpu"))


def test_v5_module_still_importable_for_xaiv5():
    assert M5.ARCH_VERSION == "upig-v5-relational-xai" and M6.ARCH_VERSION == "upig-v6-htmlfirst-xai"


@pytest.mark.parametrize("key", KEYS)
def test_explain_matches_prediction_and_is_json(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    shot = screenshot(tmp_path)
    url = "https://login.example.com/verify/account"
    raw = det.predict(url, HTML, shot)
    xai = det.explain(url, HTML, shot, steps=8)
    json.dumps(xai, allow_nan=False)
    assert xai["status"] == "OK" and xai["prediction"]["mode"] == raw["mode"] == "full"
    assert xai["prediction"]["logit"] == pytest.approx(raw["phishing_logit"], abs=1e-3)
    assert [n["node"] for n in xai["nodes"]] == ["HOST", "PATH", "HTML", "IMAGE"]
    assert [r["relation"] for r in xai["relations"]] == [
        "HOST_PATH", "HOST_HTML", "HOST_IMAGE", "HTML_IMAGE"][:2 if key == "v8" else 4]  # v8: no image relations
    readout = xai["bias"] + sum(n["readout_term"] for n in xai["nodes"] + xai["relations"])
    assert readout == pytest.approx(raw["phishing_logit"], abs=1e-2)
    assert 0 < len(xai["top_features"]) <= 10 and 0 < len(xai["top_text_regions"]) <= 8
    assert all(r["direction"] in ("toward_phishing", "toward_benign", "neutral") for r in xai["top_features"])
    assert xai["gradcam"]["grid"] is not None
    if key in BOUNDED:
        assert xai["decision"]["final_mode"] == "full"
        assert xai["decision"]["text_logit"] + xai["decision"]["visual_adjustment_logit"] == pytest.approx(
            raw["phishing_logit"], abs=1e-3)
    else:
        assert xai["decision"] is None


@pytest.mark.parametrize("key", KEYS)
def test_explain_url_only(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    xai = det.explain("http://198.51.100.7/paypal/login", None, None, steps=8)
    assert xai["prediction"]["mode"] == "url"
    assert [n["node"] for n in xai["nodes"]] == ["HOST", "PATH"]
    assert [r["relation"] for r in xai["relations"]] == ["HOST_PATH"]
    assert all(r["part"] in ("host", "path") for r in xai["top_text_regions"])

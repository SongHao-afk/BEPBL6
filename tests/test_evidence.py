"""Readable signs (``app.evidence``) on tiny RANDOMLY INITIALIZED checkpoints: the bookkeeping, not the meaning."""
import json

import numpy as np
import pytest
import torch

from app import upig_v6_xai as M6
from app.concepts import BY_CODE, CONCEPTS, ODD_TLDS
from app.evidence import brand_in, encoded_positions, host_signs, shapley, split_signal
from app.upig_model import UPIGDetector

from test_upig_detector import screenshot, write_checkpoint

URL = "https://trade.example-shop.best/start"
HTML = """<html><head><title>Trade AI bot</title></head><body><h1>Let AI trade for you</h1>
<p>Earn up to 12% profit every week.</p><p>Offer expires in 2 hours.</p><p>We like trees and rivers.</p>
<a href="https://t.me/trade_bot">Open</a><form method="post" action="https://collector.example.net/save">
<input type="password" name="pw"></form></body></html>"""


def by_code(grounded):
    return {s["code"]: s for s in grounded["signs"]}


@pytest.mark.parametrize("key", ["v6", "v7", "v8", "v5"])
def test_signs_are_measured_by_rescoring_the_page(tmp_path, key):
    write_checkpoint(tmp_path, key)
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    shot = screenshot(tmp_path)
    page = det.predict(URL, HTML, shot)
    grounded = det.explain(URL, HTML, shot, steps=8)["signs"]
    json.dumps(grounded, allow_nan=False)
    signs = by_code(grounded)
    assert grounded["status"] == "OK" and grounded["title"] == "Trade AI bot"
    assert {"odd_tld", "investment", "urgency", "messaging", "cross_form", "credentials"} <= set(signs)
    assert grounded["logit"] == pytest.approx(page["phishing_logit"], abs=1e-3)
    # Shapley values add up to the effect of removing every named sign
    assert sum(s["effect"] for s in signs.values()) == pytest.approx(
        grounded["logit"] - grounded["logit_without_signs"], abs=2e-3)
    # removing the TLD is exactly the same page on a .com address
    swapped = det.predict(URL.replace(".best", ".com"), HTML, shot)
    assert signs["odd_tld"]["logit_without"] == pytest.approx(swapped["phishing_logit"], abs=1e-3)
    toward = 1 if page["prediction"] == "PHISHING" else -1
    for s in signs.values():
        if s["used"]:
            assert s["effect"] * toward >= 0.5 and (grounded["logit"] - s["logit_without"]) * toward > 0
    assert signs["credentials"]["counted"] and not signs["investment"]["counted"]
    assert "https://t.me/trade_bot" in [p["text"] for p in signs["messaging"]["pieces"]]
    assert all("trees and rivers" not in p["text"] for s in signs.values() for p in s["pieces"])


def test_removing_text_blanks_only_its_bytes(tmp_path):
    write_checkpoint(tmp_path, "v6")
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    html = "<html><body><p>Win a prize today, congratulations to you.</p></body></html>"
    grounded = det.explain("https://example.org/", html, None, steps=8)["signs"]
    (sign,) = grounded["signs"]
    batch, _ = det.prepare_input("https://example.org/", html, None)
    signal = M6.compact_html_signal(html)
    start = len("BODY ")
    batch["html_bytes"][0, start:len(signal)] = 0
    with torch.inference_mode():
        expected = float(det.model(batch, "url_html")[0])
    assert signal.startswith("BODY ") and sign["code"] == "prize"
    assert sign["logit_without"] == pytest.approx(expected, abs=1e-3)


def test_url_only_and_pages_without_signs(tmp_path):
    write_checkpoint(tmp_path, "v6")
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    grounded = det.explain("https://sv.example.edu.vn/", None, None, steps=8)["signs"]
    assert [s["code"] for s in grounded["signs"]] == ["public_org"] and grounded["unnamed"] == []
    empty = det.explain("https://example.org/", "<html><body><p>Trees and rivers.</p></body></html>", None, steps=8)["signs"]
    assert empty["signs"] == [] and empty["logit"] == empty["logit_without_signs"]


def test_a_failure_keeps_the_rest_of_the_xai(tmp_path, monkeypatch):
    write_checkpoint(tmp_path, "v6")
    det = UPIGDetector(tmp_path, torch.device("cpu"))
    monkeypatch.setattr("app.upig_model.ground_evidence", lambda *a, **k: 1 / 0)
    xai = det.explain(URL, HTML, None, steps=8)
    assert xai["status"] == "OK" and xai["signs"] == {"status": "FAILED", "error": "ZeroDivisionError: division by zero",
                                                      "signs": []}


def test_host_parts():
    codes = lambda host, registered, suffix: [(c, part) for c, part, _ in host_signs(host, registered, suffix)]
    assert codes("www.shop.live", "shop.live", "live") == [("odd_tld", ".live")]
    assert codes("vietcombank-otp.vercel.app", "vercel.app", "app") == [
        ("brand_mismatch", "vietcombank"), ("free_hosting", ".vercel.app")]
    assert codes("www.vietcombank.com.vn", "vietcombank.com.vn", "com.vn") == [("official_brand", "vietcombank.com.vn")]
    assert codes("hssv.duytan.edu.vn", "duytan.edu.vn", "edu.vn") == [("public_org", ".edu.vn")]
    assert codes("dut.udn.vn", "udn.vn", "vn") == [("vn_domain", ".vn")]
    assert codes("198.51.100.7", "198.51.100.7", "") == [("ip_host", "198.51.100.7")]
    assert codes("example.com", "example.com", "com") == []
    assert brand_in("Pineapple recipes", "food.example") is None  # whole names only
    assert "com" not in ODD_TLDS and "vn" not in ODD_TLDS


def test_signal_pieces_map_to_the_truncated_input():
    html = "<html><head><title>Tiêu đề</title></head><body>" + "".join(
        f"<p>Câu số {i} nói về chuyện khác.</p>" for i in range(90)) + "</body></html>"
    signal = M6.compact_html_signal(html)
    ids = M6.byte_encode(signal, 300)
    where = encoded_positions(signal, 300)
    for char, pos in zip(signal, where):
        if pos is not None and pos + len(char.encode()) <= 300:
            assert bytes((ids[pos:pos + len(char.encode())] - 1).tolist()).decode("utf-8", "replace")[0] in (char, "�")
    assert None in where and where[-1] is not None
    pieces = split_signal(signal)
    assert pieces[0][0] == "title" and signal[pieces[0][1]:pieces[0][2]] == "Tiêu đề"
    body = [signal[a:b] for kind, a, b in pieces if kind == "body"]
    assert "Câu số 3 nói về chuyện khác." in body and all(len(p) <= 160 for p in body)


def test_shapley_of_a_known_game():
    # v = 2*a + 3*b + 4*a*b
    values = np.array([0.0, 2.0, 3.0, 9.0])
    assert shapley(values, 2).tolist() == [4.0, 5.0]


def test_concept_table():
    assert len(BY_CODE) == len(CONCEPTS)
    for c in CONCEPTS:
        assert c.side in ("risk", "trust") and c.title and c.why
        assert set(c.html_features) <= set(M6.HTML_KEYS)
        assert c.query.isascii()  # fixed questions, never page text

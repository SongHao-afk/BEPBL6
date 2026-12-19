"""Copy of each finished scan in Google Drive (through the Apps Script web app)."""
import base64
import json
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

from app import jobs
from app.archive import DriveArchive, data_text, folder_name
from app.config import Settings

NOW = datetime(2026, 12, 19, 4, 5, 6, tzinfo=timezone.utc)
RESULT = {
    "prediction": "PHISHING", "phishing_probability": 0.91, "threshold": 0.5, "final_url": "https://pay.example.com/login",
    "features_used": {"url": True, "html": True, "screenshot": False}, "html_status": "OK",
    "xai": {"status": "OK", "nodes": list(range(500))},
    "brand_analysis": {"status": "SUSPECTED_IMPERSONATION", "brand_name": "PayPal\nInc", "official_domains": ["paypal.com"],
                       "logos": [{"data_uri": "data:image/png;base64,AAAA"}],
                       "bkb": {"status": "IN_BKB", "brand_id": "lookup:Q483959", "brand_name": "PayPal", "matched_by": "name"}},
}
EXPLANATION = {"headline": "Nhiều khả năng là trang lừa đảo", "summary": "Mức nghi ngờ: cao.",
               "reasons": [{"title": "Đòi mật khẩu", "seen": "Trang viết: “Đăng nhập”"}], "facts": [], "advice": ["Đừng nhập."]}


def answer(data, status=200):
    response = MagicMock(status_code=status)
    response.json.return_value = data
    response.raise_for_status.side_effect = None if status < 400 else RuntimeError("http")
    return response


def archive(session, **settings):
    values = {"drive_archive_url": "https://script.google.com/macros/s/abc/exec", "drive_archive_token": "tok", **settings}
    return DriveArchive(Settings(**values), session=session)


def wait(a, total):
    deadline = time.time() + 5
    while a.saved + a.failed < total and time.time() < deadline:
        time.sleep(.01)


def test_folder_name_and_text():
    assert folder_name("1a2b3c4d5e6f", "https://Pay.Example.com/x?y=1", RESULT, NOW) == "20261219_040506_pay.example.com_PHISHING_1a2b3c4d"
    assert folder_name("1a2b3c4d", "https://[::1]/", {}, NOW).endswith("___1_UNKNOWN_1a2b3c4d")
    text = data_text("1a2b3c4d5e6f", "https://pay.example.com/login", RESULT, EXPLANATION, NOW)
    for line in ("scan_id: 1a2b3c4d5e6f", "scanned_at_utc: 2026-12-19 04:05:06", "url: https://pay.example.com/login",
                 "prediction: PHISHING", "phishing_probability: 0.91", "inputs_used: url, html",
                 "brand_name: PayPal Inc", "official_domains: paypal.com", "bkb_status: IN_BKB", "bkb_brand_id: lookup:Q483959",
                 "headline: Nhiều khả năng là trang lừa đảo", "reason: Đòi mật khẩu | Trang viết: “Đăng nhập”", "advice: Đừng nhập."):
        assert line in text.splitlines(), line
    stored = json.loads(text.split("[result_json]\n", 1)[1])
    assert "xai" not in stored and "logos" not in stored["brand_analysis"] and stored["prediction"] == "PHISHING"
    assert "[explanation]" not in data_text("x", "https://a.b/", {"prediction": "BENIGN"}, None, NOW)


def test_archive_keeps_discovery_evidence_separate_from_bkb_classification():
    analysis = {"provider": "brand_discovery", "status": "POSSIBLE_EXISTING", "scope": "PAGE",
                "site_host": "shop.example.org", "site_name": "Local Shop", "identity_verified": False,
                "candidates": [{"name": "Local Shop"}, {"name": "Shop Plus"}],
                "bkb": {"status": "NOT_CHECKED", "classification_reason": "BIR_NOT_CONFIGURED"}}
    text = data_text("sample", "https://shop.example.org/", {**RESULT, "brand_analysis": analysis})
    assert "brand_provider: brand_discovery" in text
    assert "brand_candidates: Local Shop, Shop Plus" in text
    assert "identity_verified: False" in text
    assert "classification_reason: BIR_NOT_CONFIGURED" in text


def test_upload():
    session = MagicMock()
    session.post.return_value = answer({"ok": True, "folder_url": "https://drive.google.com/x"})
    a = archive(session)
    assert a.available()
    a.submit("1a2b3c4d5e6f", "https://pay.example.com/login", RESULT, b"\xff\xd8jpeg", EXPLANATION)
    wait(a, 1)
    assert a.stats() == {"enabled": True, "saved": 1, "failed": 0, "last_error": None}
    call = session.post.call_args
    assert call.args[0] == "https://script.google.com/macros/s/abc/exec" and call.kwargs["timeout"] == 60
    body = call.kwargs["json"]
    assert body["token"] == "tok" and body["folder"].endswith("_pay.example.com_PHISHING_1a2b3c4d")
    assert [f["name"] for f in body["files"]] == ["data.txt", "screenshot.jpg"]
    assert "prediction: PHISHING" in body["files"][0]["text"] and base64.b64decode(body["files"][1]["base64"]) == b"\xff\xd8jpeg"
    a.submit("2", "https://a.example/", {"prediction": "BENIGN"})            # no screenshot: only the text file
    wait(a, 2)
    assert [f["name"] for f in session.post.call_args.kwargs["json"]["files"]] == ["data.txt"]
    a.close()


def test_failures_are_counted_and_do_not_raise():
    session = MagicMock()
    session.post.side_effect = [answer({"ok": False, "error": "bad token"}), answer({}, 500), RuntimeError("https://secret-url")]
    a = archive(session)
    for i in range(3):
        a.submit(str(i), "https://a.example/", {"prediction": "BENIGN"})
    wait(a, 3)
    assert (a.saved, a.failed) == (0, 3) and "secret-url" not in (a.last_error or "")
    a.submit("x", "https://a.example/", "not a dict")                            # ignored
    assert a.failed == 3


def test_disabled_without_an_https_url():
    for url in ("", "http://script.google.com/x", "ftp://x", "https://user:pw@host/x", "not a url"):
        a = archive(MagicMock(), drive_archive_url=url)
        assert not a.available() and a.stats()["enabled"] is False
        a.submit("1", "https://a.example/", RESULT)                              # no worker, no error
    assert "tok" not in repr(Settings(drive_archive_token="tok", drive_archive_url="https://x/secret"))


def test_scan_manager_archives_each_finished_scan():
    service, store = MagicMock(), MagicMock()
    service.scan_url.return_value = {"prediction": "BENIGN", jobs.SCREENSHOT_KEY: b"jpg"}
    manager = jobs.ScanManager(service, archive=store)
    job = manager.submit("https://a.example/")
    deadline = time.time() + 5
    while manager.jobs[job["scan_id"]]["status"] != "completed" and time.time() < deadline:
        time.sleep(.01)
    args = store.submit.call_args.args
    assert args[0] == job["scan_id"] and args[1] == "https://a.example/" and args[2]["prediction"] == "BENIGN" and args[3] == b"jpg"
    service.scan_url.side_effect = RuntimeError("boom")                         # a failed scan is not archived
    failed = manager.submit("https://b.example/")
    while manager.jobs[failed["scan_id"]]["status"] != "failed" and time.time() < deadline:
        time.sleep(.01)
    assert store.submit.call_count == 1
    manager.close()

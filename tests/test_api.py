import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeDetector:
    epoch = 7
    device = "cpu"
    thresholds = {"url": 0.45, "url_html": 0.50, "url_image": 0.52, "full": 0.55}

    def predict(self, url, html, screenshot):
        mode = "full" if html and screenshot else "url"
        return {"mode": mode, "phishing_probability": 0.8, "threshold": 0.55 if mode == "full" else 0.45,
                "prediction": "PHISHING"}


def config(tmp_path, **kwargs):
    params = dict(models_dir=tmp_path / "missing", api_key="test-secret", enable_browser=False,
                  enable_requests=False, max_pending_scans=2)
    params.update(kwargs)
    return Settings(**params)


def test_missing_checkpoints_health_and_503(tmp_path):
    with TestClient(create_app(config(tmp_path))) as c:
        h = c.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is False
        assert "upig_v7_htmlbiased_best.pt" in h.json()["model_error"]
        assert c.get("/ready").status_code == 503
        assert c.post("/api/v1/predict", json={"url": "https://example.org"},
                      headers={"X-API-Key": "test-secret"}).status_code == 503
        assert c.get("/docs").status_code == 200


def test_auth_predict_and_scan_job(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        svc = c.app.state.service
        svc.model = FakeDetector()
        assert c.post("/api/v1/predict", json={"url": "example.org"}).status_code == 401
        headers = {"X-API-Key": "test-secret"}
        res = c.post("/api/v1/predict", json={"url": "example.org"}, headers=headers)
        assert res.status_code == 200
        assert res.json()["mode"] == "url"
        assert res.json()["prediction"] == "PHISHING"
        assert res.json()["features_used"] == {"url": True, "html": False, "screenshot": False}
        assert c.post("/api/v1/scans", json={"url": "http://127.0.0.1"},
                      headers=headers).status_code == 422

        monkeypatch.setattr("app.main.validate_public_url", lambda x: x)
        monkeypatch.setattr(svc, "scan_url", lambda url: {
            "url": url, "mode": "full", "prediction": "PHISHING", "phishing_probability": 0.8,
            "threshold": 0.55})
        created = c.post("/api/v1/scans", json={"url": "https://example.org"}, headers=headers)
        assert created.status_code == 202
        job_id = created.json()["scan_id"]
        assert len(job_id) == 32
        for _ in range(100):
            result = c.get(f"/api/v1/scans/{job_id}", headers=headers)
            if result.json()["status"] == "completed":
                break
            time.sleep(.01)
        assert result.status_code == 200
        assert result.json()["result"]["mode"] == "full"
        assert c.get("/api/v1/scans/not-an-id", headers=headers).status_code == 404


def test_queue_capacity(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path, max_pending_scans=1))) as c:
        svc = c.app.state.service
        svc.model = FakeDetector()
        monkeypatch.setattr("app.main.validate_public_url", lambda x: x)
        import threading
        event = threading.Event()
        def block_scan(url):
            event.wait(timeout=2)
            return {"prediction": "BENIGN"}
        monkeypatch.setattr(svc, "scan_url", block_scan)
        headers = {"X-API-Key": "test-secret"}
        a = c.post("/api/v1/scans", json={"url": "https://a.org"}, headers=headers)
        b = c.post("/api/v1/scans", json={"url": "https://b.org"}, headers=headers)
        assert a.status_code == 202
        assert b.status_code == 429
        event.set()


def test_scan_screenshot_endpoint(tmp_path, monkeypatch):
    jpeg = b"\xff\xd8\xff\xe0fake-jpeg-bytes"
    with TestClient(create_app(config(tmp_path))) as c:
        svc = c.app.state.service
        svc.model = FakeDetector()
        monkeypatch.setattr("app.main.validate_public_url", lambda x: x)
        results = iter([{"url": "https://a.org", "mode": "full", "_screenshot_jpeg": jpeg},
                        {"url": "https://b.org", "mode": "url"}])
        monkeypatch.setattr(svc, "scan_url", lambda url: next(results))
        headers = {"X-API-Key": "test-secret"}

        def finished(job_id):
            for _ in range(200):
                body = c.get(f"/api/v1/scans/{job_id}", headers=headers).json()
                if body["status"] == "completed":
                    return body
                time.sleep(.01)
            raise AssertionError("scan did not finish")

        with_shot = finished(c.post("/api/v1/scans", json={"url": "https://a.org"}, headers=headers).json()["scan_id"])
        assert "_screenshot_jpeg" not in with_shot["result"]
        path = with_shot["result"]["screenshot_url"]
        assert path == f"/api/v1/scans/{with_shot['scan_id']}/screenshot"
        assert c.get(path).status_code == 401
        shot = c.get(path, headers=headers)
        assert shot.status_code == 200 and shot.content == jpeg
        assert shot.headers["content-type"] == "image/jpeg"

        without = finished(c.post("/api/v1/scans", json={"url": "https://b.org"}, headers=headers).json()["scan_id"])
        assert "screenshot_url" not in without["result"]
        assert c.get(f"/api/v1/scans/{without['scan_id']}/screenshot", headers=headers).status_code == 404
        assert c.get("/api/v1/scans/not-an-id/screenshot", headers=headers).status_code == 404


def test_screenshot_store_keeps_only_newest(monkeypatch):
    from app import jobs
    monkeypatch.setattr(jobs, "MAX_STORED_SCREENSHOTS", 2)
    manager = jobs.ScanManager(service=None)
    try:
        for i in range(3):
            manager.jobs[f"{i:032x}"] = {"status": "completed", "_updated": time.monotonic(), "_screenshot": b"x"}
            manager._limit_screenshots()
        assert [manager.screenshot(f"{i:032x}") for i in range(3)] == [None, b"x", b"x"]
    finally:
        manager.close()


def test_screenshot_preview_is_jpeg(tmp_path):
    from PIL import Image
    from app.service import UPIGService
    png = tmp_path / "shot.png"
    Image.new("RGB", (1440, 900), (30, 120, 200)).save(png)
    data = UPIGService._screenshot_preview(png)
    assert data[:2] == b"\xff\xd8"
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert UPIGService._screenshot_preview(tmp_path / "broken.png") is None
    assert UPIGService._screenshot_preview(None) is None


class ExplainingDetector(FakeDetector):
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def explain(self, url, html, screenshot):
        self.calls.append((url, html, screenshot))
        if self.fail:
            raise RuntimeError("boom")
        return {"status": "OK", "nodes": []}


def wait_completed(c, job_id, headers):
    for _ in range(200):
        body = c.get(f"/api/v1/scans/{job_id}", headers=headers).json()
        if body["status"] == "completed":
            return body
        time.sleep(.01)
    raise AssertionError("scan did not finish")


def test_explain_flag_adds_xai(tmp_path, monkeypatch):
    with TestClient(create_app(config(tmp_path))) as c:
        svc = c.app.state.service
        svc.model = det = ExplainingDetector()
        headers = {"X-API-Key": "test-secret"}
        plain = c.post("/api/v1/predict", json={"url": "example.org"}, headers=headers).json()
        assert "xai" not in plain and det.calls == []
        res = c.post("/api/v1/predict", json={"url": "example.org", "explain": True}, headers=headers)
        assert res.status_code == 200 and res.json()["xai"] == {"status": "OK", "nodes": []}
        assert len(det.calls) == 1 and det.calls[0][1:] == (None, None)

        seen = []
        monkeypatch.setattr("app.main.validate_public_url", lambda x: x)
        monkeypatch.setattr(svc, "scan_url", lambda url, explain=False: seen.append(explain) or {"url": url})
        for flag in (True, False):
            body = {"url": "https://a.org", "explain": True} if flag else {"url": "https://a.org"}
            created = c.post("/api/v1/scans", json=body, headers=headers)
            assert created.status_code == 202
            wait_completed(c, created.json()["scan_id"], headers)
        assert seen == [True, False]


def test_xai_failure_does_not_fail_prediction(tmp_path):
    with TestClient(create_app(config(tmp_path))) as c:
        c.app.state.service.model = ExplainingDetector(fail=True)
        res = c.post("/api/v1/predict", json={"url": "example.org", "explain": True},
                     headers={"X-API-Key": "test-secret"})
        assert res.status_code == 200 and res.json()["prediction"] == "PHISHING"
        assert res.json()["xai"]["status"] == "FAILED" and "boom" in res.json()["xai"]["error"]


def test_scan_explains_the_crawled_inputs(tmp_path, monkeypatch):
    from app import safe_crawler
    from app.service import UPIGService
    svc = UPIGService(config(tmp_path))
    svc.model = det = ExplainingDetector()
    monkeypatch.setattr(safe_crawler, "capture_public", lambda url, folder, **kw: {
        "html": "<html>x</html>", "screenshot": None, "html_status": "CAPTURED",
        "screenshot_status": "FAILED", "attempts": 1, "final_url": url})
    result = svc.scan_url("https://a.org", explain=True)
    assert result["xai"]["status"] == "OK"
    assert det.calls == [("https://a.org", "<html>x</html>", None)]
    assert "xai" not in svc.scan_url("https://a.org")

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
        assert "upig_phase2_best.pt" in h.json()["model_error"]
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

"""HTTP API for Flutter / Android / iOS clients."""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings
from .jobs import QueueFull, ScanManager
from .service import UPIGService
from .url_safety import UnsafeURL, normalize_http_url, validate_public_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class URLPayload(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048,
                     examples=["https://example.org/"])


def create_app(config: Settings | None = None) -> FastAPI:
    cfg = config or Settings.from_env()
    service = UPIGService(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.initialize()
        app.state.scans = ScanManager(service, cfg.max_pending_scans, cfg.job_ttl_seconds)
        yield
        app.state.scans.close()

    app = FastAPI(
        title="U-PIG Phishing Detection API",
        description="Client-server multimodal URL scanner, using your trained U-PIG checkpoints",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.cfg = cfg
    if cfg.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cfg.cors_origins),
                           allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"])

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        if cfg.api_key and not hmac.compare_digest(x_api_key or "", cfg.api_key):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    def require_model():
        if not service.ready:
            raise HTTPException(status_code=503, detail=service.model_error or "Model is unavailable")

    @app.get("/health", tags=["service"])
    def health():
        return {"status": "ok" if service.ready else "model_unavailable",
                "model_loaded": service.ready, "model_error": service.model_error,
                "browser_enabled": cfg.enable_browser,
                "queue": app.state.scans.counts()}

    @app.get("/ready", tags=["service"])
    def ready():
        require_model()
        return {"ready": True}

    @app.get("/api/v1/model", tags=["model"], dependencies=[Depends(require_api_key)])
    def model_info():
        return service.metadata()

    @app.post("/api/v1/predict", tags=["inference"], dependencies=[Depends(require_api_key)])
    def predict_url(payload: URLPayload):
        """URL-only U-PIG prediction, optionally enriched by external Brand Lookup."""
        require_model()
        try:
            url = normalize_http_url(payload.url)
        except UnsafeURL as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return service.predict_url_only(url)
        except Exception as exc:
            logging.exception("URL-only inference failed")
            raise HTTPException(status_code=500, detail="Model inference failed") from exc

    @app.post("/api/v1/scans", status_code=status.HTTP_202_ACCEPTED,
              tags=["inference"], dependencies=[Depends(require_api_key)])
    def start_scan(payload: URLPayload):
        """Queue a URL+HTML+screenshot scan. Poll GET /api/v1/scans/{scan_id}."""
        require_model()
        try:
            url = validate_public_url(payload.url)
        except UnsafeURL as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return app.state.scans.submit(url)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "10"}) from exc

    @app.get("/api/v1/scans/{scan_id}", tags=["inference"],
             dependencies=[Depends(require_api_key)])
    def scan_status(scan_id: str):
        if len(scan_id) != 32 or not all(ch in "0123456789abcdef" for ch in scan_id):
            raise HTTPException(status_code=404, detail="Scan not found")
        job = app.state.scans.get(scan_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Scan not found or expired")
        return job

    return app


app = create_app()

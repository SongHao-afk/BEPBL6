"""HTTP API for Flutter / Android / iOS clients."""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Settings
from .explanation import RagExplainer
from .jobs import QueueFull, ScanManager
from .service import UPIGService
from .url_safety import UnsafeURL, normalize_http_url, validate_public_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def check_scan_id(scan_id: str):
    if len(scan_id) != 32 or not all(ch in "0123456789abcdef" for ch in scan_id):
        raise HTTPException(status_code=404, detail="Scan not found")


class URLPayload(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048,
                     examples=["https://example.org/"])
    explain: bool = Field(False, description="Also return the XAI explanation in result.xai (exact node/relation "
                                             "Shapley, Integrated Gradients, signed Grad-CAM, RAG query candidates); "
                                             "adds about 1-2 s. Scans also get a Vietnamese explanation for normal "
                                             "users: see result.explanation_url")


def create_app(config: Settings | None = None) -> FastAPI:
    cfg = config or Settings.from_env()
    service = UPIGService(cfg)
    explainer = RagExplainer(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.initialize()
        app.state.scans = ScanManager(service, cfg.max_pending_scans, cfg.job_ttl_seconds, explainer=explainer)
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
                "explanation_enabled": explainer.available(),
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
            return service.predict_url_only(url, explain=payload.explain)
        except Exception as exc:
            logging.exception("URL-only inference failed")
            raise HTTPException(status_code=500, detail="Model inference failed") from exc

    @app.post("/api/v1/scans", status_code=status.HTTP_202_ACCEPTED,
              tags=["inference"], dependencies=[Depends(require_api_key)])
    def start_scan(payload: URLPayload):
        """Queue a URL+HTML+screenshot scan. Poll GET /api/v1/scans/{scan_id}. With "explain": true the result
        also carries result.xai, computed on the same HTML and screenshot."""
        require_model()
        try:
            url = validate_public_url(payload.url)
        except UnsafeURL as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            return app.state.scans.submit(url, explain=payload.explain)
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "10"}) from exc

    @app.get("/api/v1/scans/{scan_id}", tags=["inference"],
             dependencies=[Depends(require_api_key)])
    def scan_status(scan_id: str):
        check_scan_id(scan_id)
        job = app.state.scans.get(scan_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Scan not found or expired")
        return job

    @app.get("/api/v1/scans/{scan_id}/screenshot", tags=["inference"], response_class=Response,
             responses={200: {"content": {"image/jpeg": {}}, "description": "Captured viewport (1440x900)"}},
             dependencies=[Depends(require_api_key)])
    def scan_screenshot(scan_id: str):
        """Screenshot the crawler captured for a completed scan (kept in memory for JOB_TTL_SECONDS, newest 50 scans)."""
        check_scan_id(scan_id)
        data = app.state.scans.screenshot(scan_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Screenshot not found or expired")
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/scans/{scan_id}/explanation", tags=["inference"],
             dependencies=[Depends(require_api_key)])
    def scan_explanation(scan_id: str):
        """Vietnamese explanation of a scan submitted with "explain": true. It is there as soon as the scan is done;
        while status is queued or running the RAG service is still looking for its sources (about 30-60 s).
        status: queued | running | completed (see explanation.sources_status) | unavailable (see reason)."""
        check_scan_id(scan_id)
        state = app.state.scans.explanation(scan_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Scan not found or expired")
        return state

    return app


app = create_app()

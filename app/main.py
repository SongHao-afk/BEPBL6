"""HTTP API for Flutter / Android / iOS clients."""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .admin import AdminAuth, TooManyAttempts
from .archive import DriveArchive
from .bkb import BKBError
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
    brand: bool = Field(True, description="false = skip brand identification (result.brand_analysis is null); "
                                          "for quick automatic scans, used by /api/v1/scans only")


class BKBCheckPayload(BaseModel):
    url: str = Field(..., min_length=3, max_length=2048)
    texts: list[str] = Field(default_factory=list, max_length=10,
                             description="page title, site name: names in them are matched with the BKB too")


class ApprovePayload(BaseModel):
    """Reviewer's corrections; a field left out keeps the proposal's own value."""
    lookup_name: str | None = Field(None, max_length=200)
    aliases: list[str] | None = Field(None, max_length=60)
    all_legitimate_domains: list[str] | None = Field(None, max_length=30)
    official_websites: list[str] | None = Field(None, max_length=10)
    wikidata_qid: str | None = Field(None, max_length=13, description="Q12345; empty = a local id is made")
    logos: list[str] | None = Field(None, max_length=10, description="logo file names to keep; omit = all")
    note: str | None = Field(None, max_length=500)
    force: bool = Field(False, description="add although a BKB brand has the same name or domain")


class LoginPayload(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=200)


class RejectPayload(BaseModel):
    reason: str | None = Field(None, max_length=500)


# Logos come from websites: never let a browser run one as a page (an SVG can carry script).
LOGO_HEADERS = {"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; sandbox",
                "Cache-Control": "private, max-age=3600"}


def create_app(config: Settings | None = None) -> FastAPI:
    cfg = config or Settings.from_env()
    service = UPIGService(cfg)
    explainer = RagExplainer(cfg)
    archive = DriveArchive(cfg)
    admin = AdminAuth(cfg.admin_username, cfg.admin_password_hash, cfg.admin_token_secret, cfg.admin_session_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.initialize()
        app.state.scans = ScanManager(service, cfg.max_pending_scans, cfg.job_ttl_seconds, explainer=explainer,
                                      archive=archive)
        yield
        app.state.scans.close()
        archive.close()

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
                           allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key", "X-Admin-Token"])

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
        if cfg.api_key and not hmac.compare_digest(x_api_key or "", cfg.api_key):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    def require_admin(x_admin_token: str | None = Header(default=None, alias="X-Admin-Token")):
        if not admin.check(x_admin_token):
            raise HTTPException(status_code=401, detail="Admin sign-in required")

    def require_model():
        if not service.ready:
            raise HTTPException(status_code=503, detail=service.model_error or "Model is unavailable")

    def bkb():
        if not service.bkb.ready:
            raise HTTPException(status_code=503, detail=service.bkb.error or "BKB is still loading")
        return service.bkb

    def bkb_call(function, *args):
        try:
            return function(*args)
        except BKBError as exc:
            raise HTTPException(status_code=exc.status, detail={"message": exc.message, **exc.extra}) from exc

    @app.get("/health", tags=["service"])
    def health():
        return {"bkb": service.bkb.stats(),
                "status": "ok" if service.ready else "model_unavailable",
                "model_loaded": service.ready, "model_error": service.model_error,
                "browser_enabled": cfg.enable_browser,
                "explanation_enabled": explainer.available(),
                "drive_archive": archive.stats(),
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
        """URL-only U-PIG prediction with optional local Brand_Discovery hints."""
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
            return app.state.scans.submit(url, explain=payload.explain, brand=payload.brand)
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

    # ------------------------------------------------------------ Admin
    @app.post("/api/v1/admin/login", tags=["admin"], dependencies=[Depends(require_api_key)])
    def admin_login(payload: LoginPayload, request: Request):
        """Sign in as the admin. Send the returned token as X-Admin-Token to the review routes."""
        try:
            session = admin.login(payload.username, payload.password, request.client.host if request.client else "")
        except TooManyAttempts:
            raise HTTPException(status_code=429, detail="Too many wrong sign-ins. Try again in a few minutes.") from None
        if not session:
            raise HTTPException(status_code=401, detail="Wrong user name or password")
        return session

    @app.get("/api/v1/admin/me", tags=["admin"], dependencies=[Depends(require_api_key), Depends(require_admin)])
    def admin_me():
        return {"username": admin.username}

    # ------------------------------------------------------------ Brand Knowledge Base
    @app.get("/api/v1/bkb", tags=["bkb"], dependencies=[Depends(require_api_key)])
    def bkb_stats():
        return service.bkb.stats()

    @app.post("/api/v1/bkb/check", tags=["bkb"], dependencies=[Depends(require_api_key)])
    def bkb_check(payload: BKBCheckPayload):
        """BKB brands that may be the brand of this URL (by its domain, then by names in the address and texts).
        The check reads only the local BKB."""
        try:
            url = normalize_http_url(payload.url)
        except UnsafeURL as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        candidates = bkb().candidates(url, payload.texts)
        return {"url": url, "domain_in_bkb": any(c["reason"] == "domain" for c in candidates), "candidates": candidates}

    @app.get("/api/v1/bkb/brands", tags=["bkb"], dependencies=[Depends(require_api_key)])
    def bkb_search(q: str = Query(..., min_length=2, max_length=200), limit: int = Query(20, ge=1, le=50)):
        return {"brands": bkb().search(q, limit)}

    @app.get("/api/v1/bkb/library", tags=["bkb"], dependencies=[Depends(require_api_key)])
    def bkb_library(q: str = Query("", max_length=200), offset: int = Query(0, ge=0, le=1_000_000),
                    limit: int = Query(24, ge=1, le=60)):
        """One page of the whole BKB (or of a search in it), for the admin library page."""
        return bkb().browse(q, offset, limit)

    @app.get("/api/v1/bkb/brands/{brand_id}", tags=["bkb"], dependencies=[Depends(require_api_key)])
    def bkb_brand(brand_id: str):
        return bkb_call(bkb().brand, brand_id)

    @app.get("/api/v1/bkb/brands/{brand_id}/logos/{number}", tags=["bkb"], response_class=FileResponse,
             dependencies=[Depends(require_api_key)])
    def bkb_brand_logo(brand_id: str, number: int):
        path, kind = bkb_call(bkb().brand_logo, brand_id, number)
        return FileResponse(path, media_type=kind, headers=LOGO_HEADERS)

    @app.get("/api/v1/bkb/proposals", tags=["bkb"], dependencies=[Depends(require_api_key), Depends(require_admin)])
    def bkb_proposals(state: str = Query("PENDING", pattern="^(PENDING|APPROVED|REJECTED|ALL)$")):
        """Existing brand review proposals, newest first."""
        return {"proposals": bkb().proposals(None if state == "ALL" else state)}

    @app.get("/api/v1/bkb/proposals/{proposal_id}", tags=["bkb"],
             dependencies=[Depends(require_api_key), Depends(require_admin)])
    def bkb_proposal(proposal_id: str):
        return bkb_call(bkb().proposal, proposal_id)

    @app.get("/api/v1/bkb/proposals/{proposal_id}/logos/{name}", tags=["bkb"], response_class=FileResponse,
             dependencies=[Depends(require_api_key)])
    def bkb_proposal_logo(proposal_id: str, name: str):
        path, kind = bkb_call(bkb().proposal_logo, proposal_id, name)
        return FileResponse(path, media_type=kind, headers=LOGO_HEADERS)

    @app.post("/api/v1/bkb/proposals/{proposal_id}/approve", tags=["bkb"],
              dependencies=[Depends(require_api_key), Depends(require_admin)])
    def bkb_approve(proposal_id: str, payload: ApprovePayload):
        """Add the brand to the BKB: a new brands/<slug>__lookup-<id>/ folder with brand.json, embedding_input.json,
        provenance.json and logos/, plus its line in manifest.json and index.json. 409 with detail.conflicts when
        the BKB already has a brand with the same name or domain (send force=true to add it anyway)."""
        return bkb_call(bkb().approve, proposal_id, payload.model_dump(exclude_unset=True))

    @app.post("/api/v1/bkb/proposals/{proposal_id}/reject", tags=["bkb"],
              dependencies=[Depends(require_api_key), Depends(require_admin)])
    def bkb_reject(proposal_id: str, payload: RejectPayload):
        return bkb_call(bkb().reject, proposal_id, payload.reason)

    return app


app = create_app()

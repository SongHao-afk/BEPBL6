"""Exercise the sibling Brand_Discovery code with local BKB and captured HTML."""
import json
import time
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.bkb import BKBStore
from app.brand_analysis import BrandDiscovery
from app.config import ROOT, Settings
from app.main import create_app
from app.service import UPIGService


@pytest.fixture
def catalog_dir(tmp_path):
    root = tmp_path / "bkb"
    (root / "brands").mkdir(parents=True)
    brands = [
        {"id": "lookup:Q1", "name": "Shopee", "aliases": ["Shopping VN"], "domains": ["shopee.vn"]},
        {"id": "lookup:Q2", "name": "PayPal", "aliases": [], "domains": ["paypal.com"]},
        {"id": "lookup:Q3", "name": "Publisher", "aliases": [], "domains": ["blogspot.com"]},
    ]
    rows = [dict(row, logos=0, folder=row["name"]) for row in brands]
    (root / "index.json").write_text(json.dumps({"version": 1, "brands": rows}), encoding="utf-8")
    return root


@pytest.fixture
def discovery(catalog_dir):
    store = BKBStore(catalog_dir)
    assert store.load()
    return BrandDiscovery(Settings().brand_discovery_dir, store)


def test_config_uses_sibling_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BRAND_DISCOVERY_DIR", "../Brand_Discovery")
    cfg = Settings.from_env()
    assert cfg.brand_discovery_dir == ROOT.parent / "Brand_Discovery"
    monkeypatch.setenv("BRAND_DISCOVERY_DIR", str(tmp_path))
    monkeypatch.setenv("BRAND_DISCOVERY_ENABLED", "off")
    assert Settings.from_env().brand_discovery_dir == tmp_path
    assert not Settings.from_env().brand_discovery_enabled


def test_url_only_and_http_do_not_claim_page_evidence(discovery):
    for url, html in [("https://shop.shopee.vn/login?token=secret", None),
                      ("http://shopee.vn/", "<title>PayPal</title>")]:
        data = discovery.analyze(url, html)
        assert data["provider"] == "brand_discovery"
        assert data["scope"] == "URL_ONLY" and data["site_name"] is None
        assert data["brand_name"] == "Shopee"
        assert data["candidates"][0]["domain_in_bkb"] is True
        assert data["bkb"]["status"] == "NOT_CHECKED" and not data["identity_verified"]
        assert "secret" not in json.dumps(data)


def test_page_uses_real_pipeline_without_network_or_auto_proposal(discovery, monkeypatch):
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: pytest.fail("unexpected network access"))
    monkeypatch.setattr("requests.Session.request", lambda *a, **kw: pytest.fail("unexpected request"))
    html = ('<meta property="og:site_name" content="Shopee"><title>Account</title>'
            '<img alt="logo" src="https://other.example/logo.png?key=SECRET">')
    data = discovery.analyze("https://shopee.vn/", html, "https://elsewhere.org/shop?token=SECRET#section")
    assert data["status"] == data["precheck_status"] == "POSSIBLE_EXISTING"
    assert data["site_name"] == data["brand_name"] == "Shopee"
    assert data["site_host"] == "elsewhere.org" and data["scope"] == "PAGE"
    row, = data["candidates"]
    assert "page_claim" in row["match_sources"] and row["domain_in_bkb"] is False
    assert row["domains"] == ["shopee.vn"]
    assert data["bkb"]["classification_reason"] == "BIR_NOT_CONFIGURED"
    assert not data["identity_verified"] and not data["logos"]
    assert "SECRET" not in json.dumps(data)
    assert not discovery.bkb.proposals()


def test_unmatched_and_ambiguous_names_do_not_establish_identity(discovery):
    url = "https://news.example.org/"
    data = discovery.analyze(url, '<script type="application/ld+json">'
                                 '{"@type":"Organization","name":"New Company"}</script>')
    assert data["status"] == "NEEDS_VERIFICATION"
    assert data["discovery_status"] == "EVIDENCE_COLLECTED_NEEDS_INDEPENDENT_VERIFICATION"
    assert data["site_name"] == "New Company" and data["brand_name"] is None
    assert discovery.analyze(url, "<p>Hello</p>")["status"] == "NOT_FOUND"
    data = discovery.analyze("https://paypal.com", "<title>Shopee - Sale</title>")
    assert [r["name"] for r in data["candidates"]] == ["PayPal", "Shopee"]
    assert data["brand_name"] is None and not data["identity_verified"]
    assert not discovery.bkb.proposals()


def test_private_suffix_is_not_a_domain_match(discovery):
    data = discovery.analyze("https://someone.blogspot.com")
    assert data["registered_domain"] == "someone.blogspot.com"
    assert not any(c["domain_in_bkb"] for c in data["candidates"])


@pytest.mark.parametrize("label", ["BENIGN", "PHISHING"])
@pytest.mark.parametrize("enabled", [True, False])
def test_optional_analysis_does_not_change_upig_result(tmp_path, label, enabled):
    svc = UPIGService(Settings(brand_discovery_dir=tmp_path, brand_discovery_enabled=enabled))
    raw = {"prediction": label, "phishing_probability": .8, "threshold": .45, "mode": "url"}
    svc.model = Mock()
    svc.model.predict.return_value = raw
    svc.brand_discovery.analyze = Mock(wraps=svc.brand_discovery.analyze)
    result = svc.predict_url_only("https://example.org")
    assert all(result[k] == v for k, v in raw.items())
    assert (result["brand_analysis"] or {}).get("status") == ("UNAVAILABLE" if enabled else None)
    assert svc.brand_discovery.analyze.call_count == int(enabled)


@pytest.mark.parametrize("label", ["BENIGN", "PHISHING"])
def test_quick_and_full_scan_results_through_current_routes(tmp_path, catalog_dir, monkeypatch, label):
    app = create_app(Settings(models_dir=tmp_path, bkb_dir=catalog_dir))
    monkeypatch.setattr("app.main.validate_public_url", lambda url: url)
    capture = Mock(return_value={"html": "<title>PayPal</title>", "final_url": "https://example.org/",
                                 "html_status": "CAPTURED"})
    monkeypatch.setattr("app.safe_crawler.capture_public", capture)
    with TestClient(app) as api:
        svc = app.state.service
        assert svc.bkb.load()
        svc.model = Mock()
        svc.model.predict.return_value = {"prediction": label, "phishing_probability": .8,
                                          "threshold": .5, "mode": "url"}
        payload = {"url": "https://example.org/"}
        quick = api.post("/api/v1/predict", json=payload).json()
        assert quick["brand_analysis"]["status"] == "NOT_FOUND"
        capture.assert_not_called()
        svc.model.predict.return_value["mode"] = "url_html"
        job = api.post("/api/v1/scans", json=payload).json()
        for _ in range(200):
            job = api.get("/api/v1/scans/" + job["scan_id"]).json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(.01)
        assert job["status"] == "completed"
        assert job["result"]["prediction"] == label and job["result"]["phishing_probability"] == .8
        assert job["result"]["brand_analysis"]["brand_name"] == "PayPal"
        capture.assert_called_once()


def test_name_on_page_and_host_precedes_other_brands_using_same_domain(catalog_dir):
    index = catalog_dir / "index.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    data["brands"].extend([
        {"id": "lookup:Q4", "name": "News", "domains": ["shared.com"], "aliases": [], "logos": 0, "folder": "news"},
        {"id": "lookup:Q5", "name": "Shared", "domains": ["about.example"], "aliases": [], "logos": 0, "folder": "shared"},
    ])
    index.write_text(json.dumps(data), encoding="utf-8")
    store = BKBStore(catalog_dir)
    assert store.load()
    engine = BrandDiscovery(Settings().brand_discovery_dir, store)
    result = engine.analyze("https://shared.com", "<title>Shared</title>")
    assert [row["name"] for row in result["candidates"]] == ["Shared", "News"]
    assert result["brand_name"] is None and not result["identity_verified"]
    assert result["site_name_source"] == "html:title"
    assert result["candidate_profile"] is None


def test_unmatched_profile_is_limited_to_text_and_never_queued(discovery):
    html = ('<script type="application/ld+json">'
            '{"@type":"Organization","name":"Local Shop","industry":"Retail",'
            '"description":"Local bookstore","sameAs":["https://untrusted.org/user?key=SECRET"],'
            '"logo":"https://untrusted.org/logo.png"}</script>')
    data = discovery.analyze("https://example.org/?q=SECRET", html)
    assert data["scope"] == "PAGE"
    assert data["site_name_source"] == "jsonld:organization.name"
    assert data["candidate_profile"] == {"industry_hint": "Retail", "description_hint": "Local bookstore"}
    assert "SECRET" not in json.dumps(data) and "untrusted.org" not in json.dumps(data)
    assert not discovery.bkb.proposals()
    quick = discovery.analyze("https://example.org")
    assert quick["candidate_profile"] is quick["site_name_source"] is None


def test_no_catalog_returns_unavailable_without_disrupting_scans(tmp_path):
    service = UPIGService(Settings(bkb_dir=tmp_path))
    service.model = Mock()
    service.model.predict.return_value = {"prediction": "BENIGN", "phishing_probability": .03,
                                          "threshold": .5, "mode": "url"}
    result = service.predict_url_only("https://example.org")
    assert result["prediction"] == "BENIGN"
    assert result["brand_analysis"] == {"provider": "brand_discovery", "status": "UNAVAILABLE"}


def test_malformed_jsonld_text_cannot_break_api_serialization(discovery):
    html = (r'<script type="application/ld+json">'
            r'{"@type":"Organization","name":"Demo\ud800","description":"broken\udfff"}</script>')
    result = discovery.analyze("https://example.org", html)
    json.dumps(result, ensure_ascii=False).encode("utf-8")
    assert result["site_name"].startswith("Demo")


def test_native_catalog_can_run_without_backend_index_and_broken_model(tmp_path):
    # Only create test inputs under pytest's temporary directory. Use the real sibling source.
    snapshot = tmp_path / "Input_BIR/BKB/brands_summary.csv"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("brand_id,name,logo_count\nlookup:Q9,Local Shop,0\n", encoding="utf-8")
    original = snapshot.read_bytes()
    engine = BrandDiscovery(tmp_path, BKBStore(None))
    engine._src = Settings().brand_discovery_dir / "src"
    page = "https://example.org/"
    html = "<title>Local Shop</title>"
    result = engine.analyze(page, html)
    assert result["brand_name"] == "Local Shop"
    assert result["candidates"][0]["domain_in_bkb"] is None
    assert result["bkb"]["classification_reason"] == "BIR_NOT_CONFIGURED"
    (tmp_path / "models/bir").mkdir(parents=True)
    fallback = engine.analyze(page, html)
    assert fallback["bkb"]["classification_reason"] == "BIR_UNAVAILABLE"
    assert fallback["candidates"] == result["candidates"]
    assert not fallback["identity_verified"]
    assert snapshot.read_bytes() == original

def _live_page(url, name, tag, facts):
    rows = "".join(f'<div class="fact"><dt>{label}</dt><dd>{value}</dd></div>' for label, value in facts.items())
    return (f'<main><form><input type="hidden" name="csrf" value=""><input type="text" id="live-url" name="url" '
            f'value="{url}"></form><section class="panel" id="website-detail"><div class="heading-row"><h2>{name}</h2>'
            f'<span class="tag {tag}" title="x">y</span></div><dl class="facts">{rows}</dl></section></main>')


class _ReviewServer:
    """Stands in for the Brand_Discovery review server: form POST /recognize, then its page /?tab=live."""

    def __init__(self, page, statuses=(303,)):
        self.page, self.statuses, self.posts = page, list(statuses), []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs["data"]))
        return Mock(status_code=self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0])

    def get(self, url, **kwargs):
        return Mock(status_code=200, text=self.page, raise_for_status=lambda: None)


def test_remote_review_server_adds_its_verdict_and_never_breaks_local_matches(discovery, monkeypatch):
    from app.brand_analysis import RemoteBrandDiscovery, parse_live_page

    monkeypatch.setattr("app.brand_analysis.time.sleep", lambda seconds: None)
    html = "<title>Sign in</title>"
    page = _live_page("https://login.example.org/", "Sign in", "bkb-existing", {"Ứng viên BKB": "PayPal"})
    seen = parse_live_page(page, "https://login.example.org/x")
    assert seen["status"] == "POSSIBLE_EXISTING" and seen["bkb_names"] == "PayPal"
    with pytest.raises(RuntimeError, match="REMOTE_RESULT_MISMATCH"):  # the page shows another website's result
        parse_live_page(page, "https://other.example.net/")

    server = _ReviewServer(page, statuses=(409, 303))  # busy once, then accepted
    remote = RemoteBrandDiscovery("http://review.test:8000/", discovery, timeout=60, session=server)
    data = remote.analyze("https://login.example.org/", html)
    assert [url for url, _ in server.posts] == ["http://review.test:8000/recognize"] * 2
    assert server.posts[0][1]["url"] == "https://login.example.org/" and server.posts[0][1]["csrf"] == ""
    assert data["status"] == "POSSIBLE_EXISTING" and data["brand_name"] == "PayPal"
    assert data["candidates"][0]["domain_in_bkb"] is False and "bir" in data["candidates"][0]["match_sources"]
    assert data["bkb"] == {"status": "POSSIBLE_EXISTING", "classification_reason": "REMOTE_BIR",
                           "brand_id": "lookup:Q2", "brand_name": "PayPal"}

    outside = _live_page("https://www.example.org/", "Example", "bkb-not-found", {
        "Wikidata (gợi ý)": 'Example Org · <a href="https://www.wikidata.org/wiki/Q42">Q42</a> · x', "Mô tả": "An example."})
    data = RemoteBrandDiscovery("http://review.test:8000", discovery, session=_ReviewServer(outside)).analyze(
        "https://www.example.org/", "<p>hello</p>")
    assert data["status"] == "NEEDS_VERIFICATION" and data["site_name"] == "Example Org"
    assert data["candidate_profile"] == {"description_hint": "An example."} and data["bkb"]["status"] == "NOT_FOUND"

    local = discovery.analyze("https://shopee.vn/", "<title>Shopee</title>")
    for server in (_ReviewServer(page, statuses=(403,)), _ReviewServer(page)):  # refused, or someone else's result
        data = RemoteBrandDiscovery("http://review.test:8000", discovery, timeout=10, session=server).analyze(
            "https://shopee.vn/", "<title>Shopee</title>")
        assert data["bkb"]["classification_reason"].startswith("REMOTE_")
        assert {**data, "bkb": local["bkb"]} == local
    url_only = _ReviewServer(page)
    RemoteBrandDiscovery("http://review.test:8000", discovery, session=url_only).analyze("https://shopee.vn/")
    assert not url_only.posts

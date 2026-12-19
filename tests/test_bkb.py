import base64
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from app.bkb import BRAND_KEYS, BKBError, BKBStore
from app.config import Settings

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40
KEY = {"X-API-Key": "test-secret"}
ADMIN = {}          # KEY plus the admin token; filled by the api fixture


def brand_json(brand_id, name, aliases, domains):
    return {"aliases": sorted({name, *aliases}), "all_legitimate_domains": domains, "direct_domains": domains,
            "domain_evidence": [], "group_policy": "SINGLE_ENTITY",
            "logos": [{"asset_path": "logos/a.png", "sha256": "0" * 64}], "lookup_brand_id": brand_id,
            "lookup_name": name, "member_canonical_brand_ids": [], "member_qids": [brand_id.split(":")[1]],
            "official_websites": ["https://" + d for d in domains], "propagated_domains": [], "schema_version": 5,
            "source_domains": domains, "brand_library_contract_version": 1, "source_version": "v0006"}


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "bkb"
    brands = [("lookup:Q1", "Shopee", ["Shopee Vietnam", "虾皮"], ["shopee.vn", "shopee.com"], "shopee__lookup-Q1"),
              ("lookup:Q2", "PayPal", ["PayPal Holdings"], ["paypal.com"], "paypal__lookup-Q2")]
    listed = []
    for brand_id, name, aliases, domains, folder in brands:
        (root / "brands" / folder / "logos").mkdir(parents=True)
        (root / "brands" / folder / "logos" / "a.png").write_bytes(PNG)
        (root / "brands" / folder / "brand.json").write_text(
            json.dumps(brand_json(brand_id, name, aliases, domains), ensure_ascii=False), encoding="utf-8")
        listed.append({"lookup_brand_id": brand_id, "lookup_name": name, "path": "brands/" + folder, "logo_count": 1})
    (root / "manifest.json").write_text(json.dumps(
        {"source_version": "v0006", "counts": {"brands": 2, "logos": 2}, "brands": listed}), encoding="utf-8")
    return root


@pytest.fixture
def store(root):
    store = BKBStore(root)
    assert store.load()
    return store


def lookup_result(name="Datadog", domains=("datadoghq.com",)):
    return {"brand_name": name, "aliases": ["Datadog, Inc."], "official_domains": list(domains),
            "status": "OFFICIAL_DOMAIN", "confidence": "HIGH", "sources": ["https://www.datadoghq.com/"]}


def logo(body=PNG, kind="image/png"):
    return {"url": "https://www.datadoghq.com/logo.png",
            "data_uri": f"data:{kind};base64," + base64.b64encode(body).decode()}


def test_missing_bkb_is_reported_not_raised(tmp_path):
    store = BKBStore(tmp_path / "nothing")
    assert not store.load()
    assert store.stats()["available"] is False
    assert store.candidates("https://shopee.vn") == []
    assert BKBStore(None).stats()["error"] == "BKB_DIR is not set"


def test_index_is_built_once_and_reused(root):
    assert not (root / "index.json").exists()
    assert BKBStore(root).load()
    built = (root / "index.json").read_text(encoding="utf-8")
    assert BKBStore(root).load()
    assert (root / "index.json").read_text(encoding="utf-8") == built


def test_candidates_by_domain_then_by_name(store):
    own = store.candidates("https://login.shopee.vn/account")
    assert [(c["brand_id"], c["reason"]) for c in own] == [("lookup:Q1", "domain")]
    fake = store.candidates("https://paypal-verify.blogspot.com/")
    assert [(c["brand_id"], c["reason"]) for c in fake] == [("lookup:Q2", "name")]
    assert store.candidates("https://example.org", ["Đăng nhập | Shopee Vietnam"])[0]["brand_id"] == "lookup:Q1"
    assert store.candidates("https://example.org") == []
    assert store.candidates("not a url") == []


def test_match_needs_the_name_or_a_domain(store):
    assert store.match("shopee", [], [])[0]["id"] == "lookup:Q1"
    assert store.match("PAY-PAL", [], [])[1] == "name"
    assert store.match("Some Wallet", [], ["www.paypal.com"]) == (store.brands["lookup:Q2"], "domain")
    assert store.match("Datadog", ["Shopee"], ["datadoghq.com"]) is None   # an alias alone is not enough
    assert store.domain_belongs("lookup:Q1", "https://a.b.shopee.com/x")
    assert not store.domain_belongs("lookup:Q1", "https://shopee.com.evil.test/")


def test_proposal_keeps_real_images_only_and_is_not_duplicated(store, root):
    logos = [logo(), logo(), logo(b"<html>not an image</html>"), {"url": "https://x.test/remote.png"}]
    first = store.propose(lookup_result(), "https://www.datadoghq.com/", logos)
    assert first["status"] == "PENDING" and len(first["logos"]) == 1
    assert first["logo_urls"] == ["https://x.test/remote.png"]
    assert (root / "proposals" / first["id"] / "logos" / first["logos"][0]["file"]).read_bytes() == PNG
    again = store.propose(lookup_result("DATADOG"), "https://app.datadoghq.com/login")
    assert again["id"] == first["id"] and len(again["observed"]) == 2
    assert len(store.proposals()) == 1
    with pytest.raises(BKBError):
        store.propose({"brand_name": ""}, "https://x.test")


def test_approve_writes_a_brand_folder_in_the_bkb_format(store, root):
    proposal = store.propose(lookup_result(), "https://www.datadoghq.com/", [logo()])
    done = store.approve(proposal["id"], {"wikidata_qid": "Q23036082", "aliases": ["Datadog HQ"], "note": "ok"})
    folder = root / "brands" / "datadog__lookup-Q23036082"
    brand = json.loads((folder / "brand.json").read_text(encoding="utf-8"))
    assert tuple(brand) == BRAND_KEYS == tuple(json.loads(
        (root / "brands" / "shopee__lookup-Q1" / "brand.json").read_text(encoding="utf-8")))
    assert brand["lookup_brand_id"] == "lookup:Q23036082" and brand["member_qids"] == ["Q23036082"]
    assert brand["aliases"] == ["Datadog", "Datadog HQ"]
    assert brand["all_legitimate_domains"] == ["datadoghq.com"]
    assert brand["domain_evidence"][0]["source_kind"] == "MANUAL_REVIEW"
    assert (folder / brand["logos"][0]["asset_path"]).read_bytes() == PNG
    assert list(brand["logos"][0])[:3] == ["asset_path", "sha256", "canonical_content_type"]
    assert brand["logos"][0]["quality_class"] == "BRAND_LOGO" and brand["logos"][0]["source_qid"] == "Q23036082"
    embedding = json.loads((folder / "embedding_input.json").read_text(encoding="utf-8"))
    assert list(embedding) == ["schema_version", "brand_id", "name", "aliases", "domains", "text", "logo_files"]
    assert embedding["text"] == "Name: Datadog\nAliases: Datadog, Datadog HQ\nDomains: datadoghq.com"
    assert embedding["logo_files"] == [brand["logos"][0]["asset_path"]]
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert list(provenance)[:7] == ["contract", "contract_version", "source_version", "lookup_brand_id",
                                    "member_canonical_brand_ids", "member_qids", "source_assets"]
    assert provenance["proposal_id"] == proposal["id"] and provenance["review"]["note"] == "ok"
    assert (folder / "brand.json").read_text(encoding="utf-8").startswith('{\n  "aliases": [')
    assert not list((root / "brands").glob(".adding-*"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"brands": 3, "logos": 3}
    assert manifest["brands"][-1]["path"] == "brands/datadog__lookup-Q23036082"
    assert done["proposal"]["status"] == "APPROVED" and store.proposals() == []
    saved = store.proposal(proposal["id"])
    assert saved["wikidata_qid"] == "Q23036082" and saved["aliases"] == ["Datadog HQ"]
    assert saved["review"]["logos"] == [proposal["logos"][0]["file"]]
    # The new brand is found right away, and after a restart.
    assert store.match("Datadog", [], [])[0]["id"] == "lookup:Q23036082"
    fresh = BKBStore(root)
    assert fresh.load() and fresh.candidates("https://app.datadoghq.com")[0]["reason"] == "domain"
    with pytest.raises(BKBError) as again:
        store.approve(proposal["id"])
    assert again.value.status == 409


def test_approve_without_qid_gets_a_local_id(store):
    proposal = store.propose(lookup_result("Cà phê Ông Bầu", ["ongbau.vn"]), "https://ongbau.vn/")
    brand = store.approve(proposal["id"])["brand"]
    assert brand["lookup_brand_id"].startswith("lookup:NEW") and brand["member_qids"] == []
    assert brand["folder"].startswith("cà-phê-ông-bầu__lookup-NEW")


def test_approve_refuses_duplicates_unless_forced(store):
    proposal = store.propose(lookup_result("Shopee Pay", ["shopee.vn"]), "https://pay.shopee.vn/")
    with pytest.raises(BKBError) as same_domain:
        store.approve(proposal["id"])
    assert same_domain.value.status == 409
    assert same_domain.value.extra["conflicts"][0]["brand_id"] == "lookup:Q1"
    with pytest.raises(BKBError) as same_qid:
        store.approve(proposal["id"], {"wikidata_qid": "Q1", "force": True})
    assert same_qid.value.status == 409
    for bad in ({"wikidata_qid": "12"}, {"all_legitimate_domains": ["not a domain"]}, {"lookup_name": "  "}):
        with pytest.raises(BKBError) as invalid:
            store.approve(proposal["id"], bad | {"force": True})
        assert invalid.value.status == 422
    assert store.approve(proposal["id"], {"force": True})["brand"]["lookup_name"] == "Shopee Pay"


def test_reject(store):
    proposal = store.propose(lookup_result(), "https://www.datadoghq.com/")
    assert store.reject(proposal["id"], "not a brand")["review"]["note"] == "not a brand"
    assert store.proposals() == [] and len(store.proposals("REJECTED")) == 1
    with pytest.raises(BKBError):
        store.approve(proposal["id"])
    with pytest.raises(BKBError):
        store.proposal("../../etc")


# ---------------------------------------------------------------- Brand Lookup client
def response(data):
    r = requests.Response()
    r.status_code = 200
    r._content = json.dumps(data).encode()
    r._content_consumed = True
    return r


def lookup_client(store, data):
    from app.brand_lookup import BrandLookupClient
    config = replace(Settings(), brand_lookup_enabled=True, brand_lookup_base_url="https://lookup.test",
                     brand_lookup_api_path="/api/jobs")
    session = Mock()
    session.request.return_value = response(data)
    return BrandLookupClient(config, session=session, bkb=store), session


def test_lookup_sends_candidates_and_reports_in_bkb(store):
    c, session = lookup_client(store, {"brand_name": "Shopee", "official_domains": ["shopee.vn"]})
    result = c.lookup("https://shopee-verify.blogspot.com/login?token=SECRET")
    sent = session.request.call_args_list[0].kwargs["json"]
    assert sent["url"] == "https://shopee-verify.blogspot.com/login"
    assert [b["brand_id"] for b in sent["bkb_candidates"]] == ["lookup:Q1"]
    assert result["bkb"]["status"] == "IN_BKB" and result["bkb"]["brand_id"] == "lookup:Q1"
    assert result["bkb"]["domain_in_bkb"] is False and result["bkb"]["proposal_id"] is None
    assert store.proposals() == []


def test_lookup_trusts_upstream_only_for_a_brand_the_bkb_has(store):
    c, _ = lookup_client(store, {"brand_name": "Xiapi", "bkb": {"status": "IN_BKB", "brand_id": "lookup:Q1",
                                                                 "matched_by": "chatgpt"}})
    info = c.lookup("https://shopee.vn/")["bkb"]
    assert (info["status"], info["matched_by"], info["domain_in_bkb"]) == ("IN_BKB", "chatgpt", True)
    c, _ = lookup_client(store, {"brand_name": "Datadog", "official_domains": ["datadoghq.com"],
                                 "bkb": {"status": "IN_BKB", "brand_id": "lookup:Q999"}})
    info = c.lookup("https://www.datadoghq.com/")["bkb"]
    assert info["status"] == "NOT_IN_BKB"
    assert store.proposal(info["proposal_id"])["lookup_name"] == "Datadog"


def test_lookup_without_brand_or_without_bkb(store):
    c, _ = lookup_client(store, {})
    assert c.lookup("https://unknown.test")["bkb"]["status"] == "UNKNOWN"
    assert store.proposals() == []
    c, session = lookup_client(None, {"brand_name": "Shopee"})
    assert c.lookup("https://shopee.vn")["bkb"] is None
    assert session.request.call_args.kwargs["json"] == {"url": "https://shopee.vn/"}


# ---------------------------------------------------------------- API
@pytest.fixture
def api(root, tmp_path):
    from app.main import create_app
    app = create_app(Settings(models_dir=tmp_path / "missing", api_key="test-secret", enable_browser=False,
                              enable_requests=False, bkb_dir=root))
    with TestClient(app) as client:
        app.state.service.bkb.load()
        token = client.post("/api/v1/admin/login", headers=KEY, json={"username": "admin", "password": "admin1806"})
        ADMIN.clear()
        ADMIN.update(KEY, **{"X-Admin-Token": token.json()["token"]})
        yield client, app.state.service.bkb


def test_api_needs_the_key_and_a_bkb(api, tmp_path):
    client, _ = api
    assert client.get("/api/v1/bkb/proposals").status_code in (401, 403)
    assert client.get("/health").json()["bkb"]["brands"] == 2
    from app.main import create_app
    with TestClient(create_app(Settings(models_dir=tmp_path / "missing", api_key="test-secret"))) as no_bkb:
        assert no_bkb.get("/health").json()["bkb"]["available"] is False
        token = no_bkb.post("/api/v1/admin/login", headers=KEY, json={"username": "admin", "password": "admin1806"})
        assert no_bkb.get("/api/v1/bkb/proposals", headers={**KEY, "X-Admin-Token": token.json()["token"]}).status_code == 503


def test_api_check_search_and_brand(api):
    client, _ = api
    check = client.post("/api/v1/bkb/check", headers=KEY, json={"url": "https://shopee.vn/a"}).json()
    assert check["domain_in_bkb"] is True and check["candidates"][0]["name"] == "Shopee"
    assert client.get("/api/v1/bkb/brands", headers=KEY, params={"q": "payp"}).json()["brands"][0]["name"] == "PayPal"
    assert client.get("/api/v1/bkb/brands/lookup:Q2", headers=KEY).json()["lookup_name"] == "PayPal"
    assert client.get("/api/v1/bkb/brands/lookup:Q404", headers=KEY).status_code == 404
    image = client.get("/api/v1/bkb/brands/lookup:Q2/logos/0", headers=KEY)
    assert image.content == PNG and image.headers["x-content-type-options"] == "nosniff"
    assert client.get("/api/v1/bkb/brands/lookup:Q2/logos/5", headers=KEY).status_code == 404


def test_library_lists_every_brand_by_name_and_searches_names_aliases_and_domains(api):
    client, store = api
    everything = client.get("/api/v1/bkb/library", headers=KEY).json()
    names = [brand["name"] for brand in everything["brands"]]
    assert everything["total"] == len(store.brands) == len(names) and names == sorted(names, key=str.casefold)
    page = client.get("/api/v1/bkb/library", headers=KEY, params={"offset": 1, "limit": 2}).json()
    assert [brand["name"] for brand in page["brands"]] == names[1:3] and page["total"] == everything["total"]
    found = client.get("/api/v1/bkb/library", headers=KEY, params={"q": "payp"}).json()
    assert found["total"] == 1 and found["brands"][0]["name"] == "PayPal" and found["brands"][0]["logos"] >= 1
    assert client.get("/api/v1/bkb/library", headers=KEY, params={"q": "shopee.vn"}).json()["brands"][0]["name"] == "Shopee"
    assert client.get("/api/v1/bkb/library", headers=KEY, params={"q": "no such brand"}).json() == {"total": 0, "offset": 0, "brands": []}
    assert client.get("/api/v1/bkb/library", headers=KEY, params={"limit": 500}).status_code == 422


def test_api_review_flow(api, root):
    client, store = api
    proposal = store.propose(lookup_result("Shopee Pay", ["shopee.vn"]), "https://pay.shopee.vn/", [logo()])
    base = f"/api/v1/bkb/proposals/{proposal['id']}"
    assert client.get("/api/v1/bkb/proposals", headers=KEY).status_code == 401            # the API key alone is not enough
    assert client.post(f"{base}/approve", headers=KEY, json={}).status_code == 401
    assert client.post(f"{base}/reject", headers=KEY, json={}).status_code == 401
    assert [p["id"] for p in client.get("/api/v1/bkb/proposals", headers=ADMIN).json()["proposals"]] == [proposal["id"]]
    assert client.get(f"{base}/logos/{proposal['logos'][0]['file']}", headers=KEY).content == PNG
    assert client.get(f"{base}/logos/..%2Fproposal.json", headers=KEY).status_code == 404
    conflict = client.post(f"{base}/approve", headers=ADMIN, json={})
    assert conflict.status_code == 409 and conflict.json()["detail"]["conflicts"][0]["name"] == "Shopee"
    done = client.post(f"{base}/approve", headers=ADMIN,
                       json={"force": True, "lookup_name": "ShopeePay", "all_legitimate_domains": ["shopeepay.vn"]})
    assert done.status_code == 200 and done.json()["brand"]["lookup_name"] == "ShopeePay"
    assert (root / "brands" / done.json()["brand"]["folder"] / "brand.json").is_file()
    assert client.post(f"{base}/reject", headers=ADMIN, json={}).status_code == 409
    other = store.propose(lookup_result(), "https://www.datadoghq.com/")
    assert client.post(f"/api/v1/bkb/proposals/{other['id']}/reject", headers=ADMIN,
                       json={"reason": "later"}).json()["status"] == "REJECTED"
    assert client.get("/api/v1/bkb", headers=KEY).json() == {"available": True, "error": None, "brands": 3,
                                                           "pending_proposals": 0}

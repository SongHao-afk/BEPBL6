"""Local Brand_Discovery adapter. Website claims never authorize BKB changes."""
from __future__ import annotations

import base64
import csv
import logging
import sys
import tempfile
import threading
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

from .bkb import BKBError, BKBStore, hostname_of, sniff_image

log = logging.getLogger(__name__)
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


class _CapturedPage:
    """Supply just the HTML already accepted by the U-PIG crawler."""

    def __init__(self, html: str):
        self.body = html[:1_000_000].encode("utf-8", "replace")[:1_000_000]

    def fetch_html(self, url):
        from brand_discovery.web import WebResponse

        return WebResponse(url, self.body, "text/html", 200)

    def fetch_image(self, url):
        from brand_discovery.web import WebFetchError

        raise WebFetchError("EXTERNAL_LOGO_FETCH_DISABLED")


def _website_text(value: str) -> str:
    # JSON-LD may contain escaped, unpaired surrogates. Keep the API response UTF-8 encodable.
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _domain_match(host: str, domain: str) -> bool:
    # Do not extend a BKB listing to unrelated tenants of a shared hosting service.
    if not _extract(domain).domain:
        return False
    return host == domain or (host.endswith("." + domain)
                              and _extract(host).top_domain_under_public_suffix
                              == _extract(domain).top_domain_under_public_suffix)


def _candidate_priority(row):
    # Some unrelated entries share a host (different paths on a portal).
    # Prefer corroborating hints for display only. Never discard alternatives.
    sources = row["match_sources"]
    domain = row["domain_in_bkb"] is True
    label = "domain_label" in sources
    page = "page_claim" in sources
    return ("bir" in sources, page and (domain or label), domain, page, label)


class BrandDiscovery:
    def __init__(self, root: Path, bkb: BKBStore):
        self.root = root
        self._src = root / "src"
        self.bkb = bkb
        self._catalog = None
        self._revision = None
        self._runner = None
        self._lock = threading.Lock()

    def _load_catalog(self):
        # Brand_Discovery is a sibling src-layout project, without a pip distribution.
        source = self._src / "brand_discovery" / "__init__.py"
        if not source.is_file():
            raise FileNotFoundError("Missing Brand_Discovery source")
        package = sys.modules.get("brand_discovery")
        if package is None:
            # Only the initial package import needs the sibling on the search path.
            sys.path.insert(0, str(self._src))
            try:
                package = import_module("brand_discovery")
            finally:
                sys.path.remove(str(self._src))
        if Path(package.__file__).resolve() != source.resolve():
            raise RuntimeError("Brand_Discovery source changed. Restart the backend.")
        from brand_discovery.catalog import BrandCatalog

        snapshot = self.root / "Input_BIR/BKB/brands_summary.csv"
        if snapshot.is_file():
            if self._catalog is None or self._revision is not None:
                self._catalog = BrandCatalog(snapshot)
                self._revision = None
            return self._catalog

        # Export only the three fields required by BrandCatalog, once per BKB
        # load or approval. This temporary catalog must never be used for BIR.
        with self.bkb.lock:
            if not self.bkb.ready:
                raise RuntimeError("BKB unavailable")
            revision = (id(self.bkb.brands), len(self.bkb.brands))
            if revision != self._revision:
                with tempfile.TemporaryDirectory(prefix="upig_catalog_") as directory:
                    path = Path(directory) / "brands_summary.csv"
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(("brand_id", "name", "logo_count"))
                        writer.writerows((b["id"], b["name"], b["logos"]) for b in self.bkb.brands.values())
                    self._catalog = BrandCatalog(path)
                self._revision = revision
        return self._catalog

    def _inspect(self, url, html, catalog):
        from brand_discovery.pipeline import inspect_website

        page = _CapturedPage(html)
        models = self.root / "models"
        if self._revision is None and ((models / "bir").is_dir() or (models / "bir_text_ranker").is_dir()):
            try:
                from brand_discovery.live_review import BirWebsiteRecognizer, classify_bir_bkb

                if self._runner is None:
                    self._runner = BirWebsiteRecognizer(self.root, allow_paid_fallback=False)
                else:
                    self._runner.verify_frozen_inputs()
                report = inspect_website(url, catalog=self._runner.catalog, fetcher=page, models=[self._runner.model])
                status, reason, candidates = classify_bir_bkb(report, self._runner.catalog)
                return report, status, reason, candidates
            except Exception as exc:
                log.warning("BIR unavailable (%s), using page hints", type(exc).__name__)
                reason = "BIR_UNAVAILABLE"
        else:
            reason = "BIR_NOT_CONFIGURED"
        return inspect_website(url, catalog=catalog, fetcher=page), "NOT_CHECKED", reason, []

    def _candidates(self, host, precheck, classified, names):
        found = {}

        def add(item, sources):
            key = item["brand_id"]
            row = found.setdefault(key, {"brand_id": key, "name": item["name"][:200], "match_sources": [],
                                         "domains": [], "domain_in_bkb": None})
            for source in sources:
                if source not in row["match_sources"]:
                    row["match_sources"].append(source)

        with self.bkb.lock:
            for item in classified:
                add(item, ["bir", *item["match_sources"]])
            # Supplement name-only prechecks with actual local domain and alias entries.
            for item in self.bkb.candidates(host, names):
                if item["reason"] == "domain":
                    if any(_domain_match(host, d) for d in self.bkb.brands[item["brand_id"]]["domains"]):
                        add(item, ["bkb_domain"])
                else:
                    add(item, ["bkb_name"])
            for item in precheck["candidates"]:
                add(item, item["match_sources"])
            for key, row in found.items():
                entry = self.bkb.brands.get(key)
                if entry:
                    domains = entry["domains"]
                    matches = [d for d in domains if _domain_match(host, d)]
                    row["domains"] = list(dict.fromkeys(matches + domains))[:5]
                    row["domain_in_bkb"] = bool(matches) if domains else None
                    if matches and "bkb_domain" not in row["match_sources"]:
                        row["match_sources"].append("bkb_domain")
        return sorted(found.values(), key=_candidate_priority, reverse=True)

    def _logo(self, brand_id):
        # Only embed a small local raster. Never send site-provided image URLs to Flutter.
        count = self.bkb.brands.get(brand_id, {}).get("logos", 0)
        for index in range(min(count, 5)):
            try:
                path, mime = self.bkb.brand_logo(brand_id, index)
                if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
                    continue
                with path.open("rb") as stream:
                    body = stream.read(128 * 1024 + 1)
                if len(body) <= 128 * 1024 and sniff_image(body) == mime:
                    data = base64.b64encode(body).decode("ascii")
                    return [{"data_uri": f"data:{mime};base64,{data}", "content_type": mime}]
            except (BKBError, OSError, ValueError):
                continue
        return []

    def analyze(self, url: str, html: str | None = None, final_url: str | None = None) -> dict:
        # The optional BIR model and its frozen inputs are shared across requests.
        with self._lock:
            catalog = self._load_catalog()
            from brand_discovery.web import WebSafetyError, validate_https_url

            page_url = final_url or url
            host = hostname_of(page_url)
            if not host:
                raise ValueError("Invalid website host")
            names, classified = [], []
            name_source = profile = None
            bkb_status, reason, discovery = "NOT_CHECKED", "URL_ONLY", "NOT_STARTED"
            if html:
                try:
                    page_url = validate_https_url(urlsplit(page_url)._replace(query="", fragment="").geturl())
                except WebSafetyError:
                    html = None
            if html:
                report, bkb_status, reason, classified = self._inspect(page_url, html, catalog)
                check = report["precheck"]
                hints = report["site_hints"]
                names = hints["name_hints"]
                name_source = next((e["source"] for e in hints["field_evidence"] if e["field"] == "name"), None)
                discovery = report["discovery"]["status"]
                raw_profile = report["discovery"].get("candidate_profile")
                if raw_profile:
                    # No links, image hints, raw evidence or staging payload in the client response.
                    profile = {key: _website_text(raw_profile[key]) for key in ("industry_hint", "description_hint")
                               if raw_profile.get(key)} or None
            else:
                check = catalog.precheck(page_url, [])

            candidates = self._candidates(host, check, classified, names)
            single = candidates[0] if len(candidates) == 1 and not check["candidates_truncated"] else None
            return {
                "provider": "brand_discovery",
                "status": "POSSIBLE_EXISTING" if candidates else "NEEDS_VERIFICATION" if names or profile else "NOT_FOUND",
                "scope": "PAGE" if html else "URL_ONLY",
                "site_host": host,
                "registered_domain": _extract(host).top_domain_under_public_suffix or host,
                "site_name": _website_text(names[0]) if names else None,
                "site_name_source": name_source,
                "candidate_profile": None if candidates else profile,
                "brand_name": single["name"] if single else None,
                "logos": self._logo(single["brand_id"]) if single else [],
                "identity_verified": False,
                "precheck_status": check["status"],
                "discovery_status": discovery,
                "candidates": candidates[:5],
                "candidates_truncated": len(candidates) > 5 or check["candidates_truncated"],
                "bkb": {"status": bkb_status, "classification_reason": reason,
                        "brand_id": classified[0]["brand_id"] if classified else None,
                        "brand_name": classified[0]["name"] if classified else None},
            }

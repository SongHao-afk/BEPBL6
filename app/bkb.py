"""Brand Knowledge Base (BKB) kept inside this backend.

Layout of BKB_DIR (same brand-folder format as data_bkb_v0006_embedded):
  brands/<slug>__lookup-<id>/brand.json, embedding_input.json, provenance.json, logos/
  manifest.json            list of brand folders
  index.json               small lookup index built by tools/import_bkb.py (names, aliases, domains)
  proposals/<id>/          brands the lookup found that are NOT in the BKB, waiting for a reviewer

The store answers three questions:
  candidates(url)          BKB brands that may be the brand of this URL (sent to the lookup service)
  match(name, ...)         is the brand the lookup service found already in the BKB?
  approve(proposal, ...)   a reviewer adds a new brand, written in the current brand-folder format
Nothing here fetches anything from the network.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import tldextract

log = logging.getLogger(__name__)
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
INDEX_VERSION = 1
MAX_CANDIDATES = 8
MAX_LOGO_BYTES = 400_000
MAX_PROPOSAL_LOGOS = 6
PROPOSAL_ID = re.compile(r"^[0-9]{8}_[0-9]{6}_[0-9a-f]{6}$")
BRAND_ID = re.compile(r"^lookup:[A-Za-z0-9]{1,40}$")
QID = re.compile(r"^Q[1-9][0-9]{0,11}$")
IMAGE_TYPES = {"image/png": (".png", "PNG"), "image/jpeg": (".jpg", "JPEG"), "image/webp": (".webp", "WEBP"),
               "image/gif": (".gif", "GIF"), "image/svg+xml": (".svg", "SVG"), "image/x-icon": (".ico", "ICO"),
               "image/avif": (".avif", "AVIF")}
EXTENSION_TYPES = {ext: kind for kind, (ext, _) in IMAGE_TYPES.items()} | {".jpeg": "image/jpeg", ".bmp": "image/bmp"}
BRAND_KEYS = ("aliases", "all_legitimate_domains", "direct_domains", "domain_evidence", "group_policy", "logos",
              "lookup_brand_id", "lookup_name", "member_canonical_brand_ids", "member_qids", "official_websites",
              "propagated_domains", "schema_version", "source_domains", "brand_library_contract_version",
              "source_version")


class BKBError(Exception):
    """A request the store refuses; status is the HTTP status the API should answer with."""

    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compact(text) -> str:
    """'Bank of América, N.A.' -> 'bankofaméricana': case, spaces and punctuation do not matter."""
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def usable_key(key: str) -> bool:
    """Very short Latin names ('ab', 'go') match too many things; short CJK names are real names."""
    return len(key) >= (3 if key.isascii() else 2)


def hostname_of(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip() if "://" in value else "//" + value.strip())
        host = (parsed.hostname or "").rstrip(".").encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError):
        return None
    if not host or len(host) > 253 or "." not in host or not re.fullmatch(r"[a-z0-9.-]+", host):
        return None
    if any(not label or label.startswith("-") or label.endswith("-") or len(label) > 63 for label in host.split(".")):
        return None
    return host


def registered_domain(host: str) -> str:
    parts = _extract(host)
    return f"{parts.domain}.{parts.suffix}".lower() if parts.domain and parts.suffix else host.lower()


def slug(name: str) -> str:
    """Folder name part, as in the current BKB: '1&1 AG' -> '1-1-ag', 'Café X' -> 'café-x'."""
    text = unicodedata.normalize("NFKC", name).lower()
    text = re.sub(r"-{2,}", "-", "".join(ch if ch.isalnum() else "-" for ch in text)).strip("-")
    return text[:80].strip("-") or "brand"


def sniff_image(body: bytes) -> str | None:
    head = body[:64]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:4] == b"\x00\x00\x01\x00":
        return "image/x-icon"
    if head[4:12] in (b"ftypavif", b"ftypavis"):
        return "image/avif"
    text = body[:4096].decode("utf-8", errors="ignore").lstrip("﻿").lstrip().lower()
    if text.startswith(("<?xml", "<svg", "<!--", "<!doctype svg")) and "<svg" in text:
        return "image/svg+xml"
    return None


def _write_json(path: Path, data, indent: int = 1) -> None:
    """Write next to the target, then swap: a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def _image_size(path: Path) -> tuple[int, int] | None:
    """Pixel size of a raster logo (the BKB records it); None for SVG or when Pillow cannot read the file."""
    try:
        from PIL import Image
        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _strings(value, limit: int, max_len: int = 200) -> list[str]:
    out, seen = [], set()
    for item in value if isinstance(value, list) else []:
        text = " ".join(str(item).split())[:max_len] if isinstance(item, str) else ""
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            out.append(text)
    return out[:limit]


def _domains(value, limit: int = 30) -> list[str]:
    out = []
    for item in value if isinstance(value, list) else []:
        host = hostname_of(item)
        if host and host not in out:
            out.append(host)
    return out[:limit]


def index_entry(brand: dict, folder: str) -> dict:
    return {"id": brand["lookup_brand_id"], "name": brand.get("lookup_name") or "", "folder": folder,
            "aliases": [a for a in brand.get("aliases") or [] if isinstance(a, str)],
            "domains": [d.lower() for d in brand.get("all_legitimate_domains") or [] if isinstance(d, str)],
            "logos": len(brand.get("logos") or [])}


def build_index(root: Path) -> dict:
    """Read every brands/*/brand.json (about a minute for 9,500 brands on a hard disk)."""
    entries = []
    for folder in sorted(p for p in (root / "brands").iterdir() if p.is_dir()):
        try:
            entries.append(index_entry(_read_json(folder / "brand.json"), folder.name))
        except (OSError, ValueError, KeyError) as exc:
            log.warning("BKB: skipped %s (%s)", folder.name, type(exc).__name__)
    index = {"version": INDEX_VERSION, "built_at": now_iso(), "brands": entries}
    _write_json(root / "index.json", index)
    return index


class BKBStore:
    def __init__(self, root: Path | str | None):
        self.root = Path(root) if root else None
        self.lock = threading.RLock()
        self.brands: dict[str, dict] = {}
        self.by_domain: dict[str, list[str]] = {}
        self.by_name: dict[str, list[str]] = {}
        self.error: str | None = "BKB_DIR is not set"
        self.ready = False

    # ------------------------------------------------------------------ loading
    def load(self) -> bool:
        """Load index.json (built by tools/import_bkb.py); without it, build it from the brand folders."""
        with self.lock:
            self.ready = False
            if not self.root or not (self.root / "brands").is_dir():
                self.error = f"No BKB at {self.root}: run tools/import_bkb.py" if self.root else "BKB_DIR is not set"
                return False
            try:
                path = self.root / "index.json"
                index = _read_json(path) if path.is_file() else None
                if not index or index.get("version") != INDEX_VERSION:
                    log.info("BKB: building index.json from the brand folders, this takes a while")
                    index = build_index(self.root)
                self.brands, self.by_domain, self.by_name = {}, {}, {}
                for entry in index["brands"]:
                    self._add(entry)
                (self.root / "proposals").mkdir(exist_ok=True)
            except (OSError, ValueError, KeyError) as exc:
                self.error = f"BKB could not be loaded: {type(exc).__name__}"
                log.exception("BKB load failed")
                return False
            self.ready, self.error = True, None
            log.info("BKB ready: %d brands from %s", len(self.brands), self.root)
            return True

    def _add(self, entry: dict) -> None:
        self.brands[entry["id"]] = entry
        for domain in entry["domains"]:
            self.by_domain.setdefault(domain, []).append(entry["id"])
        for name in [entry["name"], *entry["aliases"]]:
            key = compact(name)
            if usable_key(key) and entry["id"] not in self.by_name.setdefault(key, []):
                self.by_name[key].append(entry["id"])

    def stats(self) -> dict:
        return {"available": self.ready, "error": self.error, "brands": len(self.brands),
                "pending_proposals": len(self.proposals("PENDING")) if self.ready else 0}

    # ------------------------------------------------------------------ lookups
    def _by_host(self, host: str) -> list[str]:
        """Brands that list this hostname, or a parent of it down to the registered domain."""
        reg, found = registered_domain(host), []
        labels = host.split(".")
        for start in range(len(labels) - 1):
            name = ".".join(labels[start:])
            for brand_id in self.by_domain.get(name, []):
                if brand_id not in found:
                    found.append(brand_id)
            if name == reg:
                break
        return found

    def summary(self, brand_id: str, reason: str | None = None) -> dict:
        """What is sent to the lookup service and shown in the web app: short and Latin-first."""
        entry = self.brands[brand_id]
        names = sorted(dict.fromkeys(a for a in entry["aliases"] if a != entry["name"]),
                       key=lambda a: (not a.isascii(), len(a)))
        out = {"brand_id": entry["id"], "name": entry["name"], "aliases": names[:8], "domains": entry["domains"][:8]}
        if reason:
            out["reason"] = reason
        return out

    def candidates(self, url: str, texts: tuple[str, ...] | list[str] = ()) -> list[dict]:
        """BKB brands that may be the brand of this URL: its domain first, then names seen in the address
        and in the given texts (page title, site name)."""
        if not self.ready:
            return []
        host = hostname_of(url)
        if not host:
            return []
        found: dict[str, str] = {}
        with self.lock:
            for brand_id in self._by_host(host):
                found.setdefault(brand_id, "domain")
            parts = _extract(host)
            words = [parts.domain, *re.split(r"[-_.]", parts.domain), *re.split(r"[-_.]", parts.subdomain)]
            for text in texts:
                words.append(text)
                words.extend(re.split(r"\s+[|–—\-:·•»/]+\s+|\s*[|｜•·»]\s*", str(text)))
            for word in words:
                key = compact(word)
                # A short word from an address ('app', 'web', 'mail') is rarely a brand.
                if len(key) >= 4 or (not key.isascii() and usable_key(key)):
                    for brand_id in self.by_name.get(key, []):
                        found.setdefault(brand_id, "name")
            ordered = sorted(found, key=lambda b: (found[b] != "domain", self.brands[b]["name"].casefold()))
            return [self.summary(b, found[b]) for b in ordered[:MAX_CANDIDATES]]

    def match(self, name: str | None, aliases=(), domains=()) -> tuple[dict, str] | None:
        """Is this brand (as the lookup service described it) in the BKB? -> (index entry, 'domain' | 'name')."""
        if not self.ready:
            return None
        with self.lock:
            by_domain: list[str] = []
            for domain in domains or ():
                host = hostname_of(domain)
                for brand_id in self.by_domain.get(host or "", []) + self.by_domain.get(registered_domain(host or ""), []):
                    if brand_id not in by_domain:
                        by_domain.append(brand_id)
            by_name: list[str] = []
            for text in [name, *(aliases or ())]:
                key = compact(text)
                for brand_id in self.by_name.get(key, []) if usable_key(key) else []:
                    if brand_id not in by_name:
                        by_name.append(brand_id)
            both = [b for b in by_domain if b in by_name]
            if both:
                return self.brands[both[0]], "domain"
            # The brand's own name must agree before an alias alone is trusted; a shared domain is strong.
            if by_domain:
                return self.brands[by_domain[0]], "domain"
            own = [b for b in self.by_name.get(compact(name), [])] if usable_key(compact(name)) else []
            if own:
                return self.brands[own[0]], "name"
            return None

    def domain_belongs(self, brand_id: str, url: str) -> bool:
        host = hostname_of(url)
        return bool(host) and brand_id in self._by_host(host)

    def search(self, query: str, limit: int = 20) -> list[dict]:
        key = compact(query)
        if not self.ready or not key:
            return []
        host = hostname_of(query)
        with self.lock:
            hits = list(self._by_host(host)) if host else []
            hits += [b for b in self.by_name.get(key, []) if b not in hits]
            if len(hits) < limit and len(key) >= 3:
                for name_key, ids in self.by_name.items():
                    if key in name_key:
                        hits += [b for b in ids if b not in hits]
                        if len(hits) >= limit:
                            break
            return [self.summary(b) | {"logos": self.brands[b]["logos"]} for b in hits[:limit]]

    def browse(self, query: str = "", offset: int = 0, limit: int = 24) -> dict:
        """One page of the BKB for the admin library. Without a query: every brand, by name. With one: brands of
        that domain and brands with exactly that name first, then every brand whose name, alias or domain
        contains it."""
        if not self.ready:
            return {"total": 0, "offset": offset, "brands": []}
        key, text = compact(query), str(query or "").strip().casefold()
        by_name = lambda brand_id: (self.brands[brand_id]["name"].casefold(), brand_id)
        with self.lock:
            if not key:
                ids = sorted(self.brands, key=by_name)
            else:
                host = hostname_of(query)
                ids = list(self._by_host(host)) if host else []
                ids += [b for b in self.by_name.get(key, []) if b not in ids]
                first, rest = set(ids), set()
                if len(key) >= 2:
                    for name_key, found in self.by_name.items():
                        if key in name_key:
                            rest.update(found)
                    for domain, found in self.by_domain.items():
                        if text in domain:
                            rest.update(found)
                ids += sorted(rest - first, key=by_name)
            page = [{"brand_id": b, "name": self.brands[b]["name"], "aliases": self.brands[b]["aliases"][:40],
                     "domains": self.brands[b]["domains"][:40], "logos": self.brands[b]["logos"]}
                    for b in ids[offset:offset + limit]]
            return {"total": len(ids), "offset": offset, "brands": page}

    # ------------------------------------------------------------------ brand folders
    def _folder(self, brand_id: str) -> Path:
        entry = self.brands.get(brand_id)
        if not entry:
            raise BKBError(404, "Brand is not in the BKB")
        return self.root / "brands" / entry["folder"]

    def brand(self, brand_id: str) -> dict:
        folder = self._folder(brand_id)
        data = _read_json(folder / "brand.json")
        data["folder"] = folder.name
        return data

    def brand_logo(self, brand_id: str, number: int) -> tuple[Path, str]:
        folder = self._folder(brand_id)
        logos = _read_json(folder / "brand.json").get("logos") or []
        if not 0 <= number < len(logos):
            raise BKBError(404, "Logo not found")
        return self._image(folder, logos[number].get("asset_path"))

    @staticmethod
    def _image(folder: Path, relative) -> tuple[Path, str]:
        """Only files inside the folder's own logos/ are served."""
        path = (folder / str(relative or "")).resolve()
        if path.parent != (folder / "logos").resolve() or not path.is_file():
            raise BKBError(404, "Logo not found")
        return path, EXTENSION_TYPES.get(path.suffix.lower(), "application/octet-stream")

    # ------------------------------------------------------------------ proposals
    def _proposal_dir(self, proposal_id: str) -> Path:
        if not PROPOSAL_ID.fullmatch(proposal_id or ""):
            raise BKBError(404, "Proposal not found")
        path = self.root / "proposals" / proposal_id
        if not (path / "proposal.json").is_file():
            raise BKBError(404, "Proposal not found")
        return path

    def proposal(self, proposal_id: str) -> dict:
        return _read_json(self._proposal_dir(proposal_id) / "proposal.json")

    def proposal_logo(self, proposal_id: str, name: str) -> tuple[Path, str]:
        return self._image(self._proposal_dir(proposal_id), "logos/" + os.path.basename(name or ""))

    def proposals(self, status: str | None = "PENDING") -> list[dict]:
        if not self.ready:
            return []
        out = []
        with self.lock:
            for folder in sorted((self.root / "proposals").iterdir(), reverse=True):
                try:
                    data = _read_json(folder / "proposal.json")
                except (OSError, ValueError):
                    continue
                if status is None or data.get("status") == status:
                    out.append(data)
        return out

    def propose(self, lookup: dict, observed_url: str, raw_logos=(), nearest=(), prediction: str | None = None) -> dict:
        """Record a brand the lookup service found that is not in the BKB. The same brand seen again
        (same name, still pending) only gets one more observation."""
        name = " ".join(str(lookup.get("brand_name") or "").split())[:200]
        if not self.ready or not name:
            raise BKBError(409, "Nothing to propose")
        host = hostname_of(observed_url) or ""
        seen = {"url": observed_url[:2048], "registered_domain": registered_domain(host) if host else None,
                "at": now_iso(), "lookup_status": lookup.get("status"), "prediction": prediction}
        with self.lock:
            for old in self.proposals("PENDING"):
                if compact(old.get("lookup_name")) == compact(name):
                    if all(o.get("url") != seen["url"] for o in old["observed"]):
                        old["observed"] = (old["observed"] + [seen])[-20:]
                        old["updated_at"] = now_iso()
                        _write_json(self.root / "proposals" / old["id"] / "proposal.json", old)
                    return old
            proposal_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            folder = self.root / "proposals" / proposal_id
            (folder / "logos").mkdir(parents=True)
            logos, logo_urls = [], []
            for item in list(raw_logos or ())[:10]:
                saved = self._save_logo(folder / "logos", item, {g["sha256"] for g in logos})
                if saved and len(logos) < MAX_PROPOSAL_LOGOS:
                    logos.append(saved)
                elif isinstance(item, dict) and isinstance(item.get("url"), str) and not item.get("data_uri"):
                    logo_urls.append(item["url"][:2048])     # the lookup service could not download it
            domains = _domains(lookup.get("official_domains"))
            proposal = {
                "id": proposal_id, "status": "PENDING", "created_at": now_iso(), "updated_at": now_iso(),
                "lookup_name": name, "organization": lookup.get("organization"),
                "description": lookup.get("description"),
                "aliases": _strings(lookup.get("aliases"), 30), "all_legitimate_domains": domains,
                "official_websites": ["https://" + d for d in domains[:5]], "wikidata_qid": None,
                "confidence": lookup.get("confidence"), "reasoning": lookup.get("reasoning"),
                "sources": _strings(lookup.get("sources"), 20, 2048), "logos": logos, "logo_urls": logo_urls[:5],
                "observed": [seen], "nearest_bkb": list(nearest or ())[:MAX_CANDIDATES], "review": None,
            }
            _write_json(folder / "proposal.json", proposal)
            log.info("BKB: new proposal %s", proposal_id)
            return proposal

    @staticmethod
    def _save_logo(folder: Path, item, known: set[str]) -> dict | None:
        """Keep a logo the lookup service already downloaded (data URI); the bytes decide its type."""
        if not isinstance(item, dict) or not isinstance(item.get("data_uri"), str):
            return None
        match = re.fullmatch(r"data:image/[a-z0-9.+-]+;base64,([A-Za-z0-9+/]+={0,2})", item["data_uri"])
        if not match or len(match[1]) > MAX_LOGO_BYTES * 4 // 3 + 4:
            return None
        try:
            body = base64.b64decode(match[1], validate=True)
        except ValueError:
            return None
        kind = sniff_image(body)
        if not kind or len(body) > MAX_LOGO_BYTES:
            return None
        digest = hashlib.sha256(body).hexdigest()
        if digest in known:
            return None
        extension, fmt = IMAGE_TYPES[kind]
        (folder / (digest + extension)).write_bytes(body)
        url = item.get("final_url") or item.get("url")
        return {"file": digest + extension, "sha256": digest, "content_type": kind, "detected_format": fmt,
                "bytes": len(body), "source_url": url[:2048] if isinstance(url, str) else None,
                "source": item.get("source") if item.get("source") in ("chatgpt", "page") else None}

    def reject(self, proposal_id: str, reason: str | None = None) -> dict:
        with self.lock:
            proposal = self.proposal(proposal_id)
            if proposal["status"] != "PENDING":
                raise BKBError(409, f"Proposal is already {proposal['status']}")
            proposal.update(status="REJECTED", updated_at=now_iso(),
                            review={"decision": "REJECTED", "at": now_iso(), "note": (reason or "")[:500] or None})
            _write_json(self._proposal_dir(proposal_id) / "proposal.json", proposal)
            return proposal

    def approve(self, proposal_id: str, edits: dict | None = None) -> dict:
        """Add the proposed brand to the BKB in the current brand-folder format.

        edits (all optional, the proposal's own values otherwise): lookup_name, aliases, all_legitimate_domains,
        official_websites, wikidata_qid, logos (file names to keep), note, force (add although a BKB brand
        has the same name or domain).
        """
        edits = {key: value for key, value in (edits or {}).items() if value is not None}
        with self.lock:
            proposal = self.proposal(proposal_id)
            if proposal["status"] != "PENDING":
                raise BKBError(409, f"Proposal is already {proposal['status']}")
            name = " ".join(str(edits.get("lookup_name", proposal["lookup_name"]) or "").split())[:200]
            if not name:
                raise BKBError(422, "Brand name is required")
            given = edits.get("all_legitimate_domains", proposal["all_legitimate_domains"])
            domains = _domains(given)
            bad = [d for d in given if isinstance(d, str) and d.strip() and not hostname_of(d)]
            if bad:
                raise BKBError(422, f"Not a domain name: {bad[0][:80]}")
            aliases = sorted(dict.fromkeys([name, *_strings(edits.get("aliases", proposal["aliases"]), 60)]))
            websites = []
            for site in edits.get("official_websites", proposal["official_websites"]) or []:
                host = hostname_of(site)
                if host and isinstance(site, str) and site.strip().lower().startswith(("http://", "https://")):
                    websites.append(site.strip()[:300])
            qid = edits.get("wikidata_qid", proposal.get("wikidata_qid")) or None
            if qid is not None and not QID.fullmatch(str(qid)):
                raise BKBError(422, "Wikidata id must look like Q12345")
            brand_id = f"lookup:{qid}" if qid else "lookup:NEW" + uuid.uuid4().hex[:12]
            if brand_id in self.brands:
                raise BKBError(409, f"{qid} is already in the BKB as {self.brands[brand_id]['name']}",
                               conflicts=[self.summary(brand_id)])
            if not edits.get("force"):
                same = self.match(name, aliases, domains)
                if same:
                    raise BKBError(409, f"The BKB already has {same[0]['name']} with the same {same[1]}",
                                   conflicts=[self.summary(same[0]["id"], same[1])])
            keep = edits.get("logos")
            chosen = [g for g in proposal["logos"] if keep is None or g["file"] in keep]
            folder_name = f"{slug(name)}__{brand_id.replace(':', '-')}"
            target = self.root / "brands" / folder_name
            if target.exists():
                raise BKBError(409, "Brand folder already exists")
            source = self._proposal_dir(proposal_id)
            building = self.root / "brands" / f".adding-{uuid.uuid4().hex[:8]}"
            try:
                (building / "logos").mkdir(parents=True)
                logos = []
                for logo in chosen:
                    shutil.copyfile(source / "logos" / logo["file"], building / "logos" / logo["file"])
                    # Same fields, in the same order, as the logos of the imported brands.
                    entry = {"asset_path": "logos/" + logo["file"], "sha256": logo["sha256"],
                             "canonical_content_type": logo["content_type"], "declared_content_type": logo["content_type"],
                             "detected_format": logo["detected_format"], "content_type_mismatch": False,
                             "extension_mismatch": False, "format_status": "VERIFIED", "quality_class": "BRAND_LOGO",
                             "quality_reason": "REVIEWED_PROPOSAL", "source_extension": Path(logo["file"]).suffix,
                             "source_name": "brand_lookup_review", "source_qid": qid, "source_role": "BASE",
                             "source_url": logo.get("source_url"),
                             "source_page": proposal["observed"][0]["url"] if proposal["observed"] else None}
                    size = _image_size(building / "logos" / logo["file"])
                    if size:
                        entry["width"], entry["height"] = size
                    logos.append(entry)
                brand = {
                    "aliases": aliases, "all_legitimate_domains": domains, "direct_domains": domains,
                    "domain_evidence": [{"hostname": d, "is_legitimate_domain": True, "platform": None,
                                         "role": "BRAND_CONTROLLED", "source_kind": "MANUAL_REVIEW"} for d in domains],
                    "group_policy": "SINGLE_ENTITY", "logos": logos, "lookup_brand_id": brand_id, "lookup_name": name,
                    "member_canonical_brand_ids": [f"qid:{qid}"] if qid else [brand_id.replace("lookup:", "local:")],
                    "member_qids": [qid] if qid else [], "official_websites": websites, "propagated_domains": [],
                    "schema_version": 5, "source_domains": domains, "brand_library_contract_version": 1,
                    "source_version": self._source_version(),
                }
                assert tuple(brand) == BRAND_KEYS
                _write_json(building / "brand.json", brand, indent=2)
                _write_json(building / "embedding_input.json",
                            {"schema_version": 1, "brand_id": brand_id, "name": name, "aliases": aliases,
                             "domains": domains,
                             "text": f"Name: {name}\nAliases: {', '.join(aliases)}\nDomains: {', '.join(domains)}",
                             "logo_files": [g["asset_path"] for g in logos]}, indent=2)
                review = {"decision": "APPROVED", "at": now_iso(), "note": str(edits.get("note") or "")[:500] or None,
                          "brand_id": brand_id, "folder": folder_name, "logos": [g["file"] for g in chosen]}
                # The first six keys are the ones every brand folder has; the rest say where this brand came from.
                _write_json(building / "provenance.json",
                            {"contract": "brand-folder-provenance", "contract_version": 1,
                             "source_version": brand["source_version"], "lookup_brand_id": brand_id,
                             "member_canonical_brand_ids": brand["member_canonical_brand_ids"],
                             "member_qids": brand["member_qids"],
                             "source_assets": [g["source_url"] or g["asset_path"] for g in logos],
                             "source": "brand_lookup_review", "proposal_id": proposal_id, "review": review,
                             "observed": proposal["observed"], "lookup_sources": proposal["sources"],
                             "lookup_confidence": proposal.get("confidence")}, indent=2)
                os.replace(building, target)
            except Exception:
                shutil.rmtree(building, ignore_errors=True)
                raise
            entry = index_entry(brand, folder_name)
            self._add(entry)
            self._record(entry, target)
            # The proposal keeps what the reviewer actually approved, not what the lookup first said.
            proposal.update(status="APPROVED", updated_at=now_iso(), review=review, lookup_name=name,
                            aliases=[a for a in aliases if a != name], all_legitimate_domains=domains,
                            official_websites=websites, wikidata_qid=qid)
            _write_json(source / "proposal.json", proposal)
            log.info("BKB: added %s (%s)", name, brand_id)
            return {"proposal": proposal, "brand": brand | {"folder": folder_name}}

    def _source_version(self) -> str:
        try:
            return str(_read_json(self.root / "manifest.json").get("source_version") or "v0006")
        except (OSError, ValueError):
            return "v0006"

    def _record(self, entry: dict, folder: Path) -> None:
        """Keep index.json and manifest.json in step with the new folder."""
        index_path = self.root / "index.json"
        index = _read_json(index_path)
        index["brands"].append(entry)
        _write_json(index_path, index)
        manifest_path = self.root / "manifest.json"
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            digest = hashlib.sha256((folder / "brand.json").read_bytes()).hexdigest()
            manifest.setdefault("brands", []).append(
                {"lookup_brand_id": entry["id"], "lookup_name": entry["name"], "path": "brands/" + entry["folder"],
                 "logo_count": entry["logos"], "brand_json_sha256": digest})
            counts = manifest.setdefault("counts", {})
            counts["brands"] = counts.get("brands", 0) + 1
            counts["logos"] = counts.get("logos", 0) + entry["logos"]
            manifest["updated_at_utc"] = now_iso()
            _write_json(manifest_path, manifest)

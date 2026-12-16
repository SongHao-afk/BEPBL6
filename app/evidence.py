"""Which readable signs on the page did the model rely on? Measured with the model, not decided by rules.

1. Split the exact text the model reads (host, title, inputs, links, body sentences...) and name the parts that match
   a concept of ``app.concepts``. Parts without a name stay on the page and are never used as a reason.
2. Score the page again with every subset of the named signs taken out. Taking a sign out keeps the rest of the input
   as it was: its text is blanked (padding), the HTML counts that measure it become 0 and an address part is replaced
   by a neutral one (``shop.example.best`` -> ``shop.example.com``).
3. The influence of a sign is its exact Shapley value over those subsets. One deletion alone is not enough: the same
   message is often repeated on a page, and then removing one copy changes little.
4. A sign is ``used`` only if it pushes toward the verdict by at least MIN_EFFECT and removing it alone agrees.

The reference is therefore "this page without its named signs", not an empty page: v6 scores an empty input as
phishing, so explanations measured from an empty page would be distorted. Values are phishing logits, > 0 toward
PHISHING; their sum is logit(page) - logit(page without any named sign).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from .concepts import BRANDS, BY_CODE, CONCEPTS, FREE_HOSTS, ODD_TLDS, PUBLIC_ORG_SUFFIXES

MAX_SIGNS = 8            # 2**8 subsets
BATCH = 128
MIN_EFFECT = 0.5         # logits; blanking 32 random bytes of a page already moves the score by about this much
MAX_PIECE = 160          # characters of one body sentence
PREFIXES = {"TITLE": "title", "FORM": "form", "INPUT": "input", "META": "meta", "IFRAME": "iframe",
            "SCRIPT": "script", "LINK": "link", "BODY": "body"}
SENTENCE = re.compile(r"(?<=[.!?…;])\s+|\s*[|•·]\s*|\n+")


@dataclass
class Sign:
    code: str
    html: list[int] = field(default_factory=list)      # positions in html_bytes
    struct: list[int] = field(default_factory=list)    # HTML_KEYS indexes
    host: bool = False                                 # also names a part of the host
    pieces: list[dict] = field(default_factory=list)   # readable parts: kind, text, ig


# ------------------------------------------------------------------------------------------ reading the input
def split_signal(signal: str) -> list[tuple[str, int, int]]:
    """(kind, start, end) character spans of ``compact_html_signal`` output; body text is cut into sentences."""
    out: list[tuple[str, int, int]] = []
    pos, body = 0, None
    for line in signal.split("\n"):
        head = line.split(" ", 1)[0]
        kind = PREFIXES.get(head) if line.startswith(head + " ") else None
        if kind == "body":
            body = pos + len(head) + 1
            break
        if kind is None and out:                       # a script or attribute that contains line breaks
            out[-1] = (out[-1][0], out[-1][1], pos + len(line))
        else:
            out.append((kind or "script", pos + (len(head) + 1 if kind else 0), pos + len(line)))
        pos += len(line) + 1
    if body is None:
        return out
    start = body
    cuts = [(m.start(), m.end()) for m in SENTENCE.finditer(signal, body)] + [(len(signal), len(signal))]
    for a, b in cuts:
        while a - start > MAX_PIECE:                   # menus and lists have no punctuation: cut at a space
            space = signal.rfind(" ", start + MAX_PIECE // 2, start + MAX_PIECE)
            cut = space if space > 0 else start + MAX_PIECE
            out.append(("body", start, cut))
            start = cut + 1 if space > 0 else cut
        if a > start:
            out.append(("body", start, a))
        start = max(start, b)
    return out


def encoded_positions(signal: str, size: int) -> list[int | None]:
    """Position in the model input of each character's first byte; None when head/tail truncation dropped it."""
    widths = [len(c.encode("utf-8", "replace")) for c in signal]
    total, keep, pos, out = sum(widths), size // 2, 0, []
    for w in widths:
        if total <= size or pos < keep:
            out.append(pos)
        elif pos >= total - (size - keep):
            out.append(pos - total + size)
        else:
            out.append(None)
        pos += w
    return out


def registered_domain(M, host: str) -> tuple[str, str]:
    ext = M.EXT(host)
    return (f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else host), ext.suffix or ""


def brand_in(text: str, registered: str) -> str | None:
    """A known brand named in ``text`` when ``registered`` is not one of that brand's own domains."""
    for brand, domains in BRANDS.items():
        if registered not in domains and re.search(rf"(?<![a-z]){brand}(?![a-z])", text, re.I):
            return brand
    return None


def host_signs(host: str, registered: str, suffix: str) -> list[tuple[str, str, str]]:
    """Named parts of the host: (concept code, the part, neutral replacement)."""
    out = []
    brand = brand_in(host, registered)
    if brand:
        out.append(("brand_mismatch", brand, "site"))
    free = next((f for f in FREE_HOSTS if host.endswith("." + f)), None)
    last = host.rsplit(".", 1)[-1]
    if re.fullmatch(r"[\d.]+", host) or ":" in host:
        out.append(("ip_host", host, "example.com"))
    elif "xn--" in host:
        out.append(("punycode", host, "example.com"))
    elif free:
        out.append(("free_hosting", "." + free, ".com"))
    elif suffix in PUBLIC_ORG_SUFFIXES:
        out.append(("public_org", "." + suffix, ".com"))
    elif any(registered in domains for domains in BRANDS.values()):
        out.append(("official_brand", registered, "example.com"))
    elif last in ODD_TLDS:
        out.append(("odd_tld", "." + last, ".com"))
    elif last == "vn":
        out.append(("vn_domain", "." + (suffix or last), ".com"))
    return out


def _replace_last(text: str, old: str, new: str) -> str:
    head, sep, tail = text.lower().rpartition(old)
    return head + new + tail if sep else text


def find_signs(M, batch: dict, url: str, html: str | None, attrs: dict, mode: str) -> tuple[dict[str, Sign], list, dict, str]:
    """Named signs, the host replacements, the byte positions of the unnamed text and code, and the page title."""
    signs: dict[str, Sign] = {}
    host, _ = M.url_parts(url)
    registered, suffix = registered_domain(M, host)
    replacements = host_signs(host, registered, suffix)
    for code, part, _ in replacements:
        signs.setdefault(code, Sign(code)).host = True
        signs[code].pieces.append({"kind": "host", "text": part.lstrip("."), "ig": 0.0})
    unnamed: dict[str, list[int]] = {"text": [], "code": []}
    if not M.MODES[mode][0] or not html:
        return signs, replacements, unnamed, ""

    signal = M.compact_html_signal(html[:M.HTML_LIMIT])
    size = batch["html_bytes"].shape[1]
    if M.byte_encode(signal, size).tolist() != batch["html_bytes"][0].tolist():
        raise ValueError("HTML text does not match the model input")
    where = encoded_positions(signal, size)
    used = int((batch["html_bytes"][0] != 0).sum())
    cross, title = float(batch["edge_mismatch"][0]) > 0, ""
    for kind, a, b in split_signal(signal):
        seen = [(where[i], len(signal[i].encode("utf-8", "replace"))) for i in range(a, b) if where[i] is not None]
        idx = [p + k for p, w in seen for k in range(w) if p + k < used]
        if not idx:
            continue
        text = signal[a:b].strip()
        title = title or (text if kind == "title" else "")
        if kind == "form" and cross:
            code = "cross_form"
        elif kind == "title" and brand_in(text, registered):
            code = "brand_mismatch"
        else:
            code = next((c.code for c in CONCEPTS if c.pattern and kind in c.parts and c.pattern.search(text)), None)
        if code is None:
            unnamed["text" if kind in ("title", "body") else "code"] += idx
            continue
        sign = signs.setdefault(code, Sign(code))
        sign.html += idx
        if text and len(seen) >= 0.6 * (b - a):        # most of the sentence survived the truncation
            sign.pieces.append({"kind": kind, "text": text, "ig": float(attrs["html_bytes"][idx].sum())})
    raw, _ = M.extract_html_features(html[:M.HTML_LIMIT], url)
    for concept in CONCEPTS:
        for name in concept.html_features:
            j = M.HTML_KEYS.index(name)
            if raw[j] > 0 and (concept.code != "cross_form" or cross):
                signs.setdefault(concept.code, Sign(concept.code)).struct.append(j)
    return signs, replacements, unnamed, title


# --------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def _score(M, model, batch: dict, mode: str, changes: list[dict]) -> np.ndarray:
    """Logit of the page after each change: blanked html positions, HTML counts set to 0, replaced host, no mismatch."""
    device = batch["num"].device
    has_image = M.MODES[mode][1]
    base = {k: v for k, v in batch.items() if k != "image_tensor"}
    if not has_image:
        base["has_image"] = torch.zeros_like(batch["has_image"])
    image, _ = model.encode_image({**base, "image_tensor": batch["image_tensor"]})
    out = []
    for start in range(0, len(changes), BATCH):
        part = changes[start:start + BATCH]
        rows = {k: v.repeat(len(part), *[1] * (v.dim() - 1)) for k, v in base.items()}
        for i, change in enumerate(part):
            if change.get("html"):
                rows["html_bytes"][i, change["html"]] = 0
            for j, value in change.get("struct", {}).items():
                rows["html_struct"][i, j] = value
            if change.get("host") is not None:
                ids, num = change["host"]
                rows["host"][i] = torch.from_numpy(ids).to(device)
                rows["num"][i] = torch.from_numpy(num).to(device)
            if change.get("no_mismatch"):
                rows["edge_mismatch"][i] = 0
        z = model.encode(rows, image_feat=image.expand(len(part), -1))
        out.append(model.readout(model.raw_terms(z, rows), model.mask(rows, mode)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def shapley(values: np.ndarray, n: int) -> np.ndarray:
    """Exact Shapley values; ``values[code]`` is the score of the subset whose bits are set in ``code``."""
    weight = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)])
    codes = np.arange(1 << n)
    bits = np.array([bin(c).count("1") for c in codes])
    phi = np.zeros(n)
    for i in range(n):
        rest = codes[(codes >> i & 1) == 0]
        phi[i] = (weight[bits[rest]] * (values[rest | 1 << i] - values[rest])).sum()
    return phi


def _probability(logit: float) -> float:
    return round(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit)))), 6)


def ground_evidence(M, model, scalers: dict, batch: dict, url: str, html: str | None, attrs: dict, mode: str,
                    label: str) -> dict:
    """Named signs with their measured influence, the strongest toward the verdict first. JSON types only."""
    found, replacements, unnamed, title = find_signs(M, batch, url, html, attrs, mode)
    weight = lambda s: (s.host, abs(float(attrs["html_bytes"][s.html].sum())) if s.html else 0.0, len(s.struct))
    signs = sorted(found.values(), key=weight, reverse=True)[:MAX_SIGNS]
    n, everything = len(signs), (1 << len(signs)) - 1
    host, _ = M.url_parts(url)
    zero_count = -scalers["html_mean"] / scalers["html_scale"]     # a raw HTML count of 0, scaled
    hosts: dict[str, tuple] = {}

    def without(subset: int) -> dict:
        """Change that keeps only the signs in ``subset``."""
        off = [s for i, s in enumerate(signs) if not subset >> i & 1]
        codes = {s.code for s in off}
        new_host = host
        for code, part, neutral in replacements:
            if code in codes:
                new_host = _replace_last(new_host, part, neutral)
        change = {"html": [i for s in off for i in s.html], "no_mismatch": "cross_form" in codes,
                  "struct": {j: float(zero_count[j]) for s in off for j in s.struct}}
        if new_host != host:
            if new_host not in hosts:
                address = M.normalize_url(url).replace(host, new_host, 1)
                num = (M.url_numeric(address) - scalers["url_mean"]) / scalers["url_scale"]
                hosts[new_host] = (M.byte_encode(new_host, batch["host"].shape[1]), num.astype(np.float32))
            change["host"] = hosts[new_host]
        return change

    other = [(name, idx) for name, idx in unnamed.items() if idx]
    scores = _score(M, model, batch, mode, [without(s) for s in range(1 << n)] + [{"html": idx} for _, idx in other])
    values, full = scores[:1 << n], float(scores[everything])
    phi, sign = shapley(values, n) if n else np.zeros(0), 1.0 if label == "PHISHING" else -1.0
    rows = []
    for i, s in enumerate(signs):
        alone = float(values[everything - (1 << i)])
        toward, drop = float(phi[i]) * sign, (full - alone) * sign
        pieces = sorted(s.pieces, key=lambda p: -p["ig"] * sign)
        rows.append({"code": s.code, "side": BY_CODE[s.code].side, "title": BY_CODE[s.code].title,
                     "effect": round(float(phi[i]), 4), "logit_without": round(alone, 4),
                     "probability_without": _probability(alone),
                     "used": toward >= MIN_EFFECT and drop > 0, "counted": bool(s.struct),
                     "pieces": [{"kind": p["kind"], "text": p["text"][:300], "ig": round(p["ig"], 3)} for p in pieces[:3]]})
    rows.sort(key=lambda r: -r["effect"] * sign)
    return {"status": "OK", "method": "shapley_over_named_signs", "label": label, "title": title[:200],
            "logit": round(full, 4),
            "logit_without_signs": round(float(values[0]), 4), "probability_without_signs": _probability(float(values[0])),
            "signs": rows,
            "unnamed": [{"part": name, "logit_without": round(float(v), 4), "probability_without": _probability(float(v))}
                        for (name, _), v in zip(other, scores[1 << n:])]}

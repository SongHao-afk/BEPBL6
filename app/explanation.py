"""Vietnamese explanation of a scan for normal users, and the HTTP client of the RAG service that finds its sources.

``build_explanation`` writes the whole explanation from the scan result, by code:

* ``headline``/``summary``: the verdict and the suspicion level in words;
* ``facts``: what the page does, read from the part of the page the model saw (asks for a password, invites you to
  invest...). These are descriptions, not reasons;
* ``reasons``: the signs the model really relied on. ``app.evidence`` measured each one by taking it out and scoring
  the page again. When there is none, the explanation says so instead of inventing a reason;
* ``advice``: what to do, and ``technical``: the numbers, for the collapsed section of the app.

``source_request`` then sends only fixed questions (``upig-rag-request-v2``: one per sign, never text or the address of
the scanned page) to RAGCLAUDE ``POST /api/explain``, which answers with one sentence from a trusted document for each,
translated to Vietnamese, and its link. ``merge_sources`` puts them next to the signs. Without the RAG service the
explanation is still complete; it only has no sources. Nothing here changes the U-PIG decision.
"""
from __future__ import annotations

import logging
import math
import re
from urllib.parse import urlsplit

import requests

from .concepts import BY_CODE, COM_PHISHING_RATE, ODD_TLDS, TLD_STATS_TITLE, TLD_STATS_URL
from .config import Settings

log = logging.getLogger(__name__)
SCHEMA = "upig-explanation-v2"
REQUEST_SCHEMA = "upig-rag-request-v2"
RESULT_SCHEMA = "upig-rag-explanation-v2"
MAX_RESPONSE_BYTES = 512 * 1024
MAX_FACTS = 4
MAX_SOURCED_SIGNS = 5      # the RAG service takes a few seconds per question
HIGH_LEVEL = 0.8
STRONG, MEDIUM = 3.0, 1.0  # logits, for the influence words

ADDRESS_CODES = {"brand_mismatch", "ip_host", "punycode", "free_hosting", "odd_tld"}
SUFFIX_CODES = {"odd_tld", "vn_domain", "public_org"}
ADVICE_ID, ADVICE_QUERIES = "A1", {
    "PHISHING": "What to do if you gave a scammer your password or credit card number, or paid a scammer",
    "BENIGN": "Check the website address carefully before you enter your password or personal information",
}
IF_HARMED = ("Nếu lỡ nhập mật khẩu hay số thẻ: đổi mật khẩu ngay ở trang chính thức, gọi ngân hàng để khoá thẻ, và báo "
             "công an nếu đã mất tiền.")
NODE_TEXT = {"HOST": "địa chỉ trang", "PATH": "phần đường dẫn sau tên miền",
             "HTML": "cách trang được viết (mã nguồn và nội dung chung)", "IMAGE": "hình ảnh chụp trang"}
NODE_LABELS = {"HOST": "Tên miền", "PATH": "Đường dẫn", "HTML": "Nội dung trang", "IMAGE": "Ảnh chụp"}


# ------------------------------------------------------------------------------------------------- helpers
def _num(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _pct(p: float) -> str:
    v = p * 100
    if v < 0.01:
        return "dưới 0,01%"
    if v > 99.99:
        return "trên 99,99%"
    return (f"{v:.2f}%" if v < 1 or v > 99 else f"{v:.0f}%").replace(".", ",")


def _page(result: dict) -> str:
    """Host and path of the scanned page; the query string is left out (it may carry personal tokens)."""
    raw = result.get("final_url") or result.get("url") or ""
    parts = urlsplit(raw if "://" in raw else "//" + raw)
    return ((parts.hostname or "") + (parts.path if parts.path not in ("", "/") else ""))[:300] or raw[:300]


def _why_unread(result: dict) -> str:
    """Why the page content was not read, in plain words, from the crawler's status."""
    status = str(result.get("html_status") or "")
    if status in ("HTTP_403_BLOCKED", "HTTP_429_BLOCKED", "BOT_CHALLENGE"):
        return "trang chặn máy tự động truy cập (thường là lớp chống robot, ví dụ của Cloudflare)"
    if status == "BLOCKED_OUTBOUND_URL":
        return "quy tắc an toàn mạng của hệ thống không cho mở địa chỉ này"
    if status in ("BROWSER_TIMEOUT", "REQUEST_TIMEOUT"):
        return "trang phản hồi quá lâu"
    if status == "ERROR_PAGE" or (status.startswith("HTTP_") and status[5:8].isdigit()):
        return "trang trả về trang báo lỗi"
    if status == "NOT_REQUESTED":
        return "lần kiểm tra này chỉ gửi địa chỉ, không mở trang"
    return "không tải được trang"


def _clean(text: str, limit: int = 160) -> str:
    """One line of page text for display: no control or direction characters, cut at a word."""
    text = re.sub(r"[\x00-\x1f\x7f​-‏‪-‮⁦-⁩�]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


# ------------------------------------------------------------------------------------------- wording a sign
def _seen(sign: dict) -> str | None:
    """What the page shows for this sign: the sentence, the chat link, the address part or the form's target."""
    for p in sign.get("pieces") or []:
        kind, text = p.get("kind"), str(p.get("text") or "")
        if kind == "form" and sign["code"] == "cross_form":
            host = urlsplit(text.partition("action=")[2].strip()).hostname
            if host:
                return f"Biểu mẫu gửi tới: {_clean(host, 100)}"
        elif kind == "host":
            part = _clean(text, 80)
            return f"Đuôi tên miền: .{part}" if sign["code"] in SUFFIX_CODES else f"Trong địa chỉ: {part}"
        elif kind == "link":
            parts = urlsplit(text.strip())
            if parts.hostname:
                return f"Đường dẫn tới: {_clean(parts.hostname + parts.path, 80)}"
        elif kind in ("title", "body", "meta") and _clean(text):
            return f"Trang viết: “{_clean(text)}”"
    return None


def _has_input(sign: dict) -> bool:
    return bool(sign.get("counted")) or any(p.get("kind") == "input" for p in sign.get("pieces") or [])


def _title(sign: dict, benign: bool) -> str:
    if sign["code"] == "credentials":
        if not _has_input(sign):
            return "Nhắc tới đăng nhập, mật khẩu hoặc mã OTP"
        if benign:
            return "Có ô đăng nhập"
    return BY_CODE[sign["code"]].title


def _tld_source(sign: dict) -> dict | None:
    """Published statistics for this exact TLD: more useful than a general sentence from the knowledge base."""
    tld = next((p["text"] for p in sign.get("pieces") or [] if p.get("kind") == "host"), "")
    if sign["code"] != "odd_tld" or tld not in ODD_TLDS:
        return None
    return {"title": TLD_STATS_TITLE, "url": TLD_STATS_URL, "quote": None,
            "text": f"Từ 5/2025 đến 4/2026, cứ 10.000 tên miền .{tld} thì có khoảng {round(ODD_TLDS[tld])} tên miền bị báo "
                    f"lừa đảo; với .com chỉ khoảng {round(COM_PHISHING_RATE)}."}


def _entry(sign: dict, benign: bool, used: bool) -> dict:
    effect = abs(_num(sign.get("effect")) or 0.0)
    if benign and not used:  # a normal login or payment box: how to use it safely, not a warning
        return {"code": sign["code"], "title": _title(sign, benign), "seen": None, "influence": None,
                "why": "Trang giả cũng hay dựng lại y hệt, nên luôn nhìn kỹ địa chỉ trước khi nhập.", "source": None}
    return {"code": sign["code"], "title": _title(sign, benign), "seen": _seen(sign),
            "influence": ("strong" if effect >= STRONG else "medium" if effect >= MEDIUM else "weak") if used else None,
            "why": BY_CODE[sign["code"]].why, "source": _tld_source(sign)}


def _main_node(xai: dict) -> str | None:
    """The part of the input that pushed most toward PHISHING."""
    cap = _num((xai.get("decision") or {}).get("visual_cap_logit"))
    nodes = [(_num(n.get("shapley")) or 0.0, n.get("node")) for n in xai.get("nodes") or []
             if n.get("node") in NODE_TEXT and not (n.get("node") == "IMAGE" and cap == 0)]
    score, node = max(nodes, default=(0.0, None))
    return node if score > 0 else None


def _technical(result: dict, xai: dict, grounded: dict) -> list[dict]:
    p, t = _num(result.get("phishing_probability")) or 0.0, _num(result.get("threshold")) or 0.0
    out = [{"label": "Điểm nghi ngờ của mô hình", "value": f"{_pct(p)} (từ {_pct(t)} trở lên là báo lừa đảo)"}]
    signs = [s for s in grounded.get("signs") or [] if s.get("code") in BY_CODE]
    for s in signs:
        out.append({"label": f"Thử bỏ “{BY_CODE[s['code']].title}”",
                    "value": f"điểm còn {_pct(s['probability_without'])}, mức đóng góp {s['effect']:+.2f}"})
    if len(signs) > 1:
        out.append({"label": "Thử bỏ tất cả dấu hiệu trên",
                    "value": f"điểm còn {_pct(grounded['probability_without_signs'])}"})
    for n in xai.get("nodes") or []:
        s, without = _num(n.get("shapley")), _num(n.get("probability_without_node"))
        if s is not None and n.get("node") in NODE_LABELS:
            out.append({"label": f"{NODE_LABELS[n['node']]} (Shapley)",
                        "value": f"{s:+.2f}" + (f", bỏ ra thì điểm còn {_pct(without)}" if without is not None else "")})
    cap = _num((xai.get("decision") or {}).get("visual_cap_logit"))
    if (result.get("features_used") or {}).get("screenshot") and cap == 0:
        out.append({"label": "Ảnh chụp", "value": "chỉ để tham khảo, không cộng vào điểm"})
    return out


# ------------------------------------------------------------------------------------------- the explanation
def build_explanation(result: dict) -> dict | None:
    """The explanation without sources, or None when the scan has no usable XAI."""
    xai = result.get("xai") or {}
    label = result.get("prediction")
    if xai.get("status") != "OK" or label not in ("BENIGN", "PHISHING"):
        return None
    grounded = xai.get("signs") or {}
    signs = [s for s in grounded.get("signs") or [] if s.get("code") in BY_CODE]
    benign = label == "BENIGN"
    p, t = _num(result.get("phishing_probability")) or 0.0, _num(result.get("threshold")) or 0.0
    used_inputs = result.get("features_used") or {}
    has_html, has_shot = bool(used_inputs.get("html")), bool(used_inputs.get("screenshot"))
    url_only = not (has_html or has_shot)
    page, side = _page(result), "trust" if benign else "risk"
    host = page.split("/")[0]

    used = [s for s in signs if s.get("used") and s.get("side") == side]
    if benign:  # only what the page really asks you to type; words such as "đầu tư" are normal on a normal page
        seen = [s for s in signs if s["code"] in ("credentials", "payment_info", "cross_form") and _has_input(s)]
    else:
        # An address part the model ignored is not worth showing, except a brand name on a foreign address: the most
        # useful thing for a reader to check, so it goes first.
        seen = sorted((s for s in signs if s.get("side") == "risk" and s not in used
                       and (s["code"] == "brand_mismatch" or s["code"] not in ADDRESS_CODES)),
                      key=lambda s: s["code"] != "brand_mismatch")
    reasons = [_entry(s, benign, True) for s in used]
    facts = [_entry(s, benign, False) for s in seen[:MAX_FACTS]]
    for i, entry in enumerate(reasons + facts, 1):
        entry["id"] = f"S{i}"

    if benign and url_only:
        # Only the address was scored: "no sign seen" would read as "safe", which the address alone cannot say.
        level = "medium"
        headline = "Chưa đủ thông tin để kết luận"
        summary = (f"Hệ thống không đọc được nội dung và không chụp được ảnh trang {host} vì {_why_unread(result)}. "
                   "Kết quả chưa thấy lừa đảo chỉ dựa vào địa chỉ trang nên chưa đáng tin: nhiều trang lừa đảo có "
                   "địa chỉ trông bình thường.")
        if p >= t / 2:
            summary += " Điểm nghi ngờ của địa chỉ này cũng nằm sát mức cảnh báo."
    elif benign:
        level = "low"
        if p >= t / 2:
            headline = "Chưa đủ dấu hiệu lừa đảo, nhưng nên cẩn thận"
            summary = f"Điểm nghi ngờ của trang {host} nằm sát mức cảnh báo."
        else:
            headline = "Chưa thấy dấu hiệu lừa đảo"
            summary = f"Trang {host} giống các trang bình thường mà hệ thống đã học."
    else:
        level = "high" if p >= HIGH_LEVEL else "medium"
        headline = "Nhiều khả năng là trang lừa đảo" if level == "high" else "Trang này đáng nghi"
        summary = f"Mức nghi ngờ: {'cao' if level == 'high' else 'trung bình'}."
        if not reasons:
            main = NODE_TEXT.get(_main_node(xai), "đặc điểm chung của trang")
            summary += (f" Hệ thống nghi trang này chủ yếu vì {main}, nhưng không chỉ ra được một dấu hiệu lừa đảo cụ "
                        f"thể. Có thể là báo nhầm, bạn nên kiểm tra thêm.")
        elif has_html and all(e["code"] in ADDRESS_CODES for e in reasons + facts):
            summary += (" Lý do nằm ở địa chỉ trang. Trong phần nội dung hệ thống đọc được, chưa thấy trang đòi mật khẩu, "
                        "số thẻ hay mời nạp tiền.")
    if not has_html and not (benign and url_only):
        summary += (f" Hệ thống không đọc được nội dung trang vì {_why_unread(result)}, nên chỉ đánh giá qua địa chỉ"
                    + (" và ảnh chụp." if has_shot else "."))

    if benign and url_only:
        advice = ["Chưa chắc chắn thì đừng nhập mật khẩu, số thẻ hay mã OTP trên trang này.",
                  "Nếu trình duyệt hoặc trang hiện cảnh báo lừa đảo thì đừng bấm bỏ qua cảnh báo."]
    elif benign:
        advice = [f"Chỉ nhập mật khẩu khi thanh địa chỉ ghi đúng {host}."] if any(
            e["code"] == "credentials" for e in facts) else []
        advice.append("Đây là đánh giá tự động, không phải bảo đảm. Nếu trang bất ngờ đòi mã OTP hoặc chuyển tiền thì "
                      "hãy dừng lại.")
    else:
        advice = [BY_CODE[e["code"]].advice for e in reasons + facts if BY_CODE[e["code"]].advice][:3]
        if len(advice) < 2:
            advice.append("Chưa kiểm tra chắc chắn thì đừng nhập mật khẩu, số thẻ hay chuyển tiền trên trang này.")
        advice.append("Nếu cần dùng dịch vụ này, hãy tự gõ địa chỉ chính thức hoặc gọi số chính thức để hỏi.")
    notes = [] if grounded.get("status") == "OK" else ["Không đo được các dấu hiệu cụ thể cho lần quét này."]
    return {
        "schema_version": SCHEMA, "label": label, "level": level, "headline": headline, "summary": summary,
        "page": {"address": page, "title": _clean(str(grounded.get("title") or ""), 120) or None},
        "facts": facts, "reasons": reasons, "advice": advice,
        "if_harmed": None if benign else IF_HARMED, "advice_source": None,
        "technical": _technical(result, xai, grounded),
        "sources_status": "pending", "generator": None, "notes": notes,
    }


# -------------------------------------------------------------------------------------------------- sources
def source_request(explanation: dict, case_id: str = "") -> dict:
    """Questions for the RAG service. Fixed texts only: no page text, no address."""
    items = []
    if explanation["label"] == "PHISHING":
        items = [{"id": e["id"], "query": BY_CODE[e["code"]].query}
                 for e in explanation["reasons"] + explanation["facts"] if BY_CODE[e["code"]].query][:MAX_SOURCED_SIGNS]
    items.append({"id": ADVICE_ID, "query": ADVICE_QUERIES[explanation["label"]]})
    return {"schema_version": REQUEST_SCHEMA, "case_id": case_id, "language": "vi", "items": items}


def _text(value, limit: int) -> str | None:
    return value.strip()[:limit] or None if isinstance(value, str) else None


def _link(value) -> str | None:
    """Only absolute http(s) links without credentials; the app opens them in the browser."""
    if not isinstance(value, str) or len(value) > 2048:
        return None
    parts = urlsplit(value)
    return value if parts.scheme in ("http", "https") and parts.hostname and not parts.username else None


def clean_sources(data) -> dict:
    """``{"items": {id: source}, "generator": ...}`` from the RAG answer, with bounded sizes."""
    if not isinstance(data, dict) or data.get("schema_version") != RESULT_SCHEMA:
        raise ValueError("unexpected explanation schema")
    items = {}
    for item in (data.get("items") or [])[:10]:
        if not isinstance(item, dict):
            continue
        key, quote, title, url = (_text(item.get("id"), 8), _text(item.get("quote"), 1200),
                                  _text(item.get("title"), 200), _link(item.get("url")))
        if key and quote and title and url:
            items[key] = {"title": title, "url": url, "quote": quote, "text": _text(item.get("vi"), 1200)}
    return {"items": items, "generator": _text(data.get("generator"), 80)}


def merge_sources(explanation: dict, sources: dict) -> dict:
    items = sources["items"]
    out = {**explanation, "sources_status": "completed", "generator": sources["generator"],
           "advice_source": items.get(ADVICE_ID)}
    for key in ("reasons", "facts"):
        out[key] = [{**e, "source": items.get(e["id"]) or e["source"]} for e in explanation[key]]
    if sources["generator"] and any(s["text"] for s in items.values()):
        out["notes"] = explanation["notes"] + [f"Câu trích do {sources['generator']} dịch từ tài liệu gốc. Bấm vào nguồn "
                                               f"để đọc bản gốc."]
    return out


class RagExplainer:
    """Calls the RAG service. ``available()`` is False when RAG_EXPLAIN_URL is not a usable http(s) URL."""

    def __init__(self, config: Settings, session=None):
        url = (config.rag_explain_url or "").strip().rstrip("/")
        if url and not _link(url + "/"):
            log.warning("RAG_EXPLAIN_URL is not an http(s) URL; explanations have no sources")
            url = ""
        self.base_url = url
        self.timeout = config.rag_explain_timeout_seconds
        self.headers = {"X-API-Key": config.rag_explain_api_key} if config.rag_explain_api_key else {}
        self.session = session or requests.Session()

    def available(self) -> bool:
        return bool(self.base_url)

    def sources(self, request: dict) -> dict:
        response = self.session.post(f"{self.base_url}/api/explain", json=request, headers=self.headers,
                                     timeout=(5, self.timeout))
        response.raise_for_status()
        if len(response.content) > MAX_RESPONSE_BYTES:
            raise ValueError("explanation response is too large")
        return clean_sources(response.json())

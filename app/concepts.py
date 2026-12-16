"""Names for the parts of a page the model relied on, in words a normal user understands.

This table never decides anything. ``app.evidence`` first cuts the exact model input into parts, names each part
with at most one concept from here, then measures with the model itself how much every part moved the score. A
concept is shown to the user only when that measurement says the model really used it.

``why`` is the fixed sentence used when the RAG service finds no source for ``query``. Queries are fixed texts:
nothing from the scanned page is ever sent to the RAG service.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Concept:
    code: str
    side: str                       # "risk" (looks like a scam) | "trust" (looks like a real organisation)
    title: str
    why: str
    query: str = ""                 # English retrieval query, "" = no source needed
    advice: str = ""
    parts: tuple[str, ...] = ()     # kinds of page parts this concept may name
    pattern: re.Pattern | None = None
    # HTML_KEYS that measure exactly this. Left out on purpose: n_credential_words also counts "credit card" and
    # n_payment_inputs counts every type="number" box, so they could name something the page does not do.
    html_features: tuple[str, ...] = ()


def _re(*words: str) -> re.Pattern:
    return re.compile("|".join(words), re.I)


TEXT = ("title", "body", "meta")
# Order matters: a part gets the first concept that matches it.
CONCEPTS: tuple[Concept, ...] = (
    Concept("cross_form", "risk", "Gửi dữ liệu bạn nhập sang một trang web khác",
            "Thông tin bạn gõ vào được chuyển tới một tên miền khác với trang đang mở, nên có thể rơi vào tay người lạ.",
            "A fake website sends the personal information you enter to scammers",
            "Đừng điền bất cứ thông tin gì vào biểu mẫu trên trang này.",
            parts=("form",), html_features=("n_form_external", "has_cross_host_action", "n_distinct_action_hosts")),
    Concept("wallet", "risk", "Đòi kết nối ví hoặc cụm từ khôi phục ví tiền số",
            "Ai có cụm từ khôi phục hoặc khoá riêng là lấy được toàn bộ tiền trong ví.",
            "Never share your crypto wallet recovery phrase or private key; scammers use it to steal your cryptocurrency",
            "Không nhập cụm từ khôi phục, không kết nối ví tiền số với trang này.", parts=TEXT + ("input",),
            pattern=_re(r"\b(seed|recovery|secret) phrase", r"private key", r"connect (your )?wallet", r"metamask",
                        r"trust ?wallet", r"cụm từ (khôi phục|bí mật)", r"kết nối ví", r"khoá riêng|khóa riêng")),
    Concept("payment_info", "risk", "Hỏi số thẻ ngân hàng hoặc giấy tờ tuỳ thân",
            "Số thẻ, mã CVV và giấy tờ tuỳ thân đủ để người khác rút tiền hoặc mạo danh bạn.",
            "Scammers ask for your credit card number, bank account or Social Security number to steal your money or identity",
            "Không nhập số thẻ, mã CVV hay số căn cước.", parts=TEXT + ("input",),
            pattern=_re(r"\bcvv\b", r"\bcvc\b", r"card ?(number|no\b)", r"credit card", r"debit card", r"social security",
                        r"số thẻ", r"thẻ tín dụng", r"\bcccd\b", r"căn cước", r"\bcmnd\b")),
    Concept("credentials", "risk", "Yêu cầu mật khẩu hoặc mã OTP",
            "Trang giả thường dựng ô đăng nhập giống thật để lấy mật khẩu và mã OTP.",
            "Phishing websites look like real login pages and steal the username and password you enter",
            "Không nhập mật khẩu hay mã OTP ở đây. Hãy tự gõ địa chỉ trang chính thức hoặc mở ứng dụng chính thức.",
            parts=TEXT + ("input",),
            pattern=_re(r"\bpass ?(word|code|wd)?\b", r"\b(sign|log) ?in\b", r"\botp\b", r"one[- ]time (password|code)",
                        r"verification code", r"mật khẩu", r"đăng nhập", r"mã xác (thực|minh|nhận)"),
            html_features=("n_password_inputs",)),
    Concept("account_threat", "risk", "Doạ khoá tài khoản hoặc bắt xác minh lại",
            "Kẻ lừa đảo hay doạ khoá tài khoản để bạn vội làm theo mà không kiểm tra.",
            "Phishing messages claim there is a problem with your account and ask you to confirm or verify information",
            "Nếu lo tài khoản có vấn đề, hãy liên hệ ngân hàng hoặc dịch vụ qua số chính thức.", parts=TEXT,
            pattern=_re(r"suspend", r"account (is |has been |was )?(locked|limited|disabled|restricted)",
                        r"unusual (activity|sign)", r"(verify|confirm|unlock) your (account|identity|information)",
                        r"xác (minh|thực|nhận) (lại )?(tài khoản|danh tính|thông tin)",
                        r"tài khoản[^.!?]{0,40}(khoá|khóa|tạm ngưng|hạn chế|đình chỉ)", r"mở (khoá|khóa) tài khoản")),
    Concept("messaging", "risk", "Kéo bạn sang nhắn Telegram, WhatsApp hoặc Zalo",
            "Chuyển sang nhắn riêng giúp kẻ lừa đảo tránh bị kiểm duyệt và khó bị lần ra.",
            "Scammers ask you to move the conversation to WhatsApp or Telegram",
            "Đừng nhắn tin hay gửi tiền cho tài khoản Telegram, WhatsApp, Zalo mà trang đưa ra.", parts=TEXT + ("link",),
            pattern=_re(r"\bt\.me/", r"telegram", r"\bwa\.me/", r"whatsapp", r"\bzalo\b")),
    Concept("investment", "risk", "Mời đầu tư, hứa lợi nhuận hoặc kêu gọi nạp tiền",
            "Lời mời đầu tư lời cao, dễ kiếm là kiểu lừa đảo rất phổ biến; nạp tiền xong thường không rút ra được.",
            "Investment scams promise big profits with little or no risk, often using cryptocurrency",
            "Không nạp tiền, không chuyển khoản. Không ai đảm bảo được lợi nhuận đầu tư.", parts=TEXT + ("input",),
            pattern=_re(r"\bprofit", r"passive income", r"\breturns? (on|of|shown|up)", r"\broi\b",
                        r"\bearn (up|money|\d|daily|extra)", r"trading", r"\bforex\b", r"\binvest", r"\bdeposit",
                        r"\bwithdraw", r"virtual (money|funds)", r"past performance", r"\busdt\b", r"\bbitcoin\b",
                        r"\bbtc\b", r"crypto", r"lợi nhuận", r"đầu tư", r"kiếm tiền", r"sinh lời", r"hoa hồng",
                        r"lãi suất", r"nạp tiền", r"rút tiền", r"chuyển khoản", r"đặt cọc")),
    Concept("prize", "risk", "Báo trúng thưởng, tặng quà hoặc giảm giá sốc",
            "Quà tặng hoặc giá rẻ bất thường là mồi để bạn trả phí hay để lại thông tin.",
            "Fake prize, gift or giveaway scams ask you to pay a fee or give personal information to claim a prize",
            "Không trả “phí nhận quà”, không điền thông tin để nhận thưởng.", parts=TEXT,
            pattern=_re(r"congratulations", r"you('ve| have)? (won|been selected)", r"\bwinner", r"\bprize", r"free gift",
                        r"giveaway", r"\bairdrop", r"\b[5-9]\d ?% ?(off|discount)", r"trúng thưởng", r"quà tặng",
                        r"nhận (quà|thưởng)", r"tri ân", r"giảm (giá )?(tới |đến )?[5-9]\d ?%")),
    Concept("urgency", "risk", "Hối thúc bạn phải làm ngay",
            "Tạo cảm giác gấp gáp để bạn không kịp suy nghĩ là chiêu quen thuộc của lừa đảo.",
            "Scammers pressure you to act immediately so you don't have time to think",
            "Cứ dừng lại kiểm tra: việc thật không mất đi chỉ vì bạn chậm vài phút.", parts=TEXT,
            pattern=_re(r"\bhurry\b", r"\bact now\b", r"limited[- ]time", r"expires? (in|soon|today)", r"ends? (in|today)",
                        r"only \d+ [a-z]* ?(left|remaining)", r"within \d+ (hours?|minutes?)", r"last chance",
                        r"trong vòng \d+", r"(chỉ )?còn (lại )?\d+ (giờ|phút|suất|chỗ)", r"sắp hết hạn", r"ngay lập tức",
                        r"khẩn cấp")),
    # Address concepts: found on the host by app.evidence, not by ``pattern``.
    Concept("brand_mismatch", "risk", "Nhắc tên một thương hiệu nhưng không phải địa chỉ chính thức",
            "Trang giả hay chèn tên thương hiệu vào địa chỉ hoặc tiêu đề để bạn tưởng là trang thật.",
            "Scammers create fake websites that use the name of a well-known company in the web address",
            "Hãy tự gõ địa chỉ chính thức của thương hiệu thay vì bấm vào đường dẫn được gửi."),
    Concept("ip_host", "risk", "Địa chỉ là một dãy số thay vì tên miền",
            "Dịch vụ thật hầu như luôn dùng tên miền, không bắt người dùng mở một dãy số IP.",
            "Phishing links that use an IP address instead of a domain name"),
    Concept("punycode", "risk", "Địa chỉ dùng ký tự đặc biệt dễ nhầm với chữ thường",
            "Ký tự lạ trông giống chữ cái thường có thể làm một địa chỉ giả nhìn y như thật.",
            "Lookalike domain names with similar characters used to imitate a legitimate website"),
    Concept("free_hosting", "risk", "Trang đặt trên dịch vụ tạo web miễn phí",
            "Ai cũng tạo được trang kiểu này trong vài phút mà không cần chứng minh là ai, nên hay bị lợi dụng.",
            "Phishing sites hosted on free website builders and free hosting services",
            "Ngân hàng, cơ quan nhà nước và hãng lớn không đặt trang đăng nhập trên dịch vụ web miễn phí."),
    Concept("odd_tld", "risk", "Đuôi tên miền hay bị lạm dụng",  # its source is the statistics below, not a query
            "Đuôi này rẻ, dễ đăng ký nên xuất hiện nhiều trong các trang lừa đảo. Trang thật cũng có thể dùng."),
    # Trust side: shown when the verdict is BENIGN.
    Concept("public_org", "trust", "Tên miền dành cho trường học hoặc cơ quan nhà nước",
            "Đuôi này dành cho tổ chức giáo dục hoặc cơ quan nhà nước, không phải ai cũng đăng ký được."),
    Concept("official_brand", "trust", "Địa chỉ chính thức của thương hiệu",
            "Tên miền trùng với địa chỉ chính thức của thương hiệu."),
    Concept("vn_domain", "trust", "Tên miền Việt Nam (.vn)",
            "Đăng ký tên miền .vn phải khai báo thông tin chủ sở hữu. Dù vậy, đây không phải là bảo đảm an toàn."),
    Concept("contact", "trust", "Có thông tin liên hệ, thông tin pháp lý",
            "Trang của tổ chức thật thường ghi rõ địa chỉ, số điện thoại và điều khoản sử dụng.", parts=TEXT + ("link",),
            pattern=_re(r"\bhotline\b", r"contact us", r"liên hệ", r"địa chỉ", r"điện thoại", r"mã số thuế", r"giấy phép",
                        r"privacy", r"terms of (use|service)", r"chính sách", r"điều khoản", r"all rights reserved",
                        r"bản quyền")),
    Concept("org_content", "trust", "Nội dung giới thiệu hoạt động của tổ chức",
            "Nội dung nói về hoạt động thường ngày của tổ chức, không đòi thông tin hay tiền của bạn.", parts=TEXT,
            pattern=_re(r"đại học", r"tuyển sinh", r"sinh viên", r"giảng viên", r"hội thảo", r"nghiên cứu", r"tin tức",
                        r"\buniversity\b", r"\bstudents?\b", r"\bresearch\b", r"\blibrar(y|ies)\b", r"\bour mission\b",
                        r"\babout us\b")),
)
BY_CODE = {c.code: c for c in CONCEPTS}

PUBLIC_ORG_SUFFIXES = ("edu.vn", "gov.vn", "ac.vn", "edu", "gov", "mil", "ac.uk", "gov.uk", "edu.au", "gov.au")
# Domains reported for phishing per 10,000 domains of the TLD, May 2025 - April 2026 (the two "phishing domains" tables
# of the page; .com is 53.7). Kept: at least twice the .com rate, without the country codes .cn and .jp.
TLD_STATS_URL = "https://www.cybercrimeinfocenter.org/phishing-activity-in-tlds-may-april-2026"
TLD_STATS_TITLE = "Interisle – Cybercrime Information Center"
COM_PHISHING_RATE = 53.7
ODD_TLDS = {
    "xin": 5910.0, "win": 1640.7, "icu": 1607.0, "garden": 1567.7, "cfd": 1387.4, "pro": 1200.1, "help": 1058.5,
    "mom": 996.9, "rest": 981.0, "mobi": 845.1, "qpon": 819.8, "live": 739.8, "ink": 718.4, "best": 706.6, "lat": 664.5,
    "cyou": 661.6, "top": 596.1, "wang": 540.8, "life": 525.9, "homes": 522.8, "vip": 501.0, "click": 492.7,
    "sbs": 463.5, "bond": 362.8, "cc": 319.4, "shop": 202.0, "info": 189.7, "online": 142.8, "xyz": 118.2,
}
FREE_HOSTS = ("vercel.app", "netlify.app", "pages.dev", "workers.dev", "r2.dev", "web.app", "firebaseapp.com",
              "github.io", "gitlab.io", "glitch.me", "weebly.com", "weeblysite.com", "wixsite.com", "wixstudio.com",
              "webflow.io", "framer.app", "framer.website", "blogspot.com", "wordpress.com", "sites.google.com",
              "herokuapp.com", "onrender.com", "repl.co", "replit.app", "surge.sh", "000webhostapp.com",
              "godaddysites.com", "square.site", "canva.site", "ngrok.io", "ngrok-free.app", "trycloudflare.com",
              "duckdns.org", "fly.dev", "lovable.app", "typedream.app", "gitbook.io")
# Well-known brands that scams imitate: name token -> registered domains that really belong to the brand.
BRANDS: dict[str, tuple[str, ...]] = {
    "google": ("google.com", "google.com.vn", "goo.gl", "youtube.com", "withgoogle.com", "google.dev"),
    "gmail": ("google.com", "gmail.com"), "facebook": ("facebook.com", "fb.com", "meta.com", "messenger.com"),
    "instagram": ("instagram.com",), "whatsapp": ("whatsapp.com", "whatsapp.net", "wa.me"),
    "tiktok": ("tiktok.com", "tiktokv.com", "tiktokshop.com"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "microsoftonline.com"),
    "outlook": ("live.com", "outlook.com", "microsoft.com", "office.com"), "paypal": ("paypal.com", "paypal.me"),
    "apple": ("apple.com", "icloud.com"), "icloud": ("apple.com", "icloud.com"),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.co.jp", "amazonaws.com", "aboutamazon.com"),
    "netflix": ("netflix.com",), "binance": ("binance.com", "binance.us"), "coinbase": ("coinbase.com",),
    "metamask": ("metamask.io",), "roblox": ("roblox.com",), "steam": ("steampowered.com", "steamcommunity.com"),
    "dhl": ("dhl.com", "dhl.de"), "fedex": ("fedex.com",), "usps": ("usps.com",),
    "vietcombank": ("vietcombank.com.vn",), "techcombank": ("techcombank.com", "techcombank.com.vn"),
    "vietinbank": ("vietinbank.vn", "vietinbank.com.vn"), "agribank": ("agribank.com.vn",),
    "sacombank": ("sacombank.com.vn", "sacombank.com"), "mbbank": ("mbbank.com.vn",), "vpbank": ("vpbank.com.vn",),
    "tpbank": ("tpb.vn", "tpb.com.vn"), "bidv": ("bidv.com.vn", "bidv.vn"), "momo": ("momo.vn",),
    "zalopay": ("zalopay.vn", "zalopay.com.vn"), "shopee": ("shopee.vn", "shopee.com"),
    "lazada": ("lazada.vn", "lazada.com"), "viettel": ("viettel.vn", "viettel.com.vn", "viettelpost.com.vn"),
    "vneid": ("vneid.gov.vn",), "vnpost": ("vnpost.vn",),
}

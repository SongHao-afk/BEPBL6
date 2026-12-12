# U-PIG Phishing Detection API — FastAPI + Flutter Client

## Optional Brand Lookup enrichment

The backend now adds nullable `brand_analysis` to both prediction responses and
`result` in completed scan jobs. Both `BENIGN` and `PHISHING` predictions invoke
the optional service when enabled. This supersedes the original phishing-only
scope at the user's request. U-PIG remains responsible for the label, probability,
threshold and mode; brand enrichment never reclassifies the model result.
Lookup errors return `UNAVAILABLE` and do not fail a scan. Disabled or incomplete
configuration leaves `brand_analysis` null.

Configure these values in the existing backend `.env`:

| Variable | Meaning |
| --- | --- |
| `BRAND_LOOKUP_ENABLED` | Enable optional enrichment; example defaults to false |
| `BRAND_LOOKUP_BASE_URL` | Runtime service origin; no host is embedded in Python or Flutter |
| `BRAND_LOOKUP_API_PATH` | Verified job collection path; leave empty to skip an unconfigured service |
| `BRAND_LOOKUP_TIMEOUT_SECONDS` | Total worker/ChatGPT job wait budget; default 180 seconds |
| `BRAND_LOOKUP_HTTP_TIMEOUT_SECONDS` | Timeout per POST/GET request; default 15 seconds, capped by remaining total budget |
| `BRAND_LOOKUP_CACHE_TTL_SECONDS` | Sanitized page-URL cache lifetime; default 86400 seconds, 0 disables caching |

The live frontend and API were verified on 2026-11-22: `POST /api/jobs` with
`{"url":"https://example.org/"}` creates a job, then `GET /api/jobs/{id}` yields
`pending`, `running`, or `done` with a nested `result`. The new adapter also completed
a real lookup and normalized the result as `OFFICIAL_DOMAIN`. The original
15-second total budget was too short for the worker. The total wait is now 180
seconds, separate from the 15-second HTTP timeout. With runtime settings, a live
lookup of `https://whatsapp-verify.blogspot.com/` returned WhatsApp / Meta brand
information in 19.2 seconds. Flutter monitors the scan for up to five minutes.

The lookup is submitted after either U-PIG decision, after releasing
the inference lock. Backend logs show lookup start,
validated upstream job ID, pending/running transitions and normalized completion,
without logging the user URL. If a caller times out, the same client can resume
its known upstream job for up to ten minutes instead of submitting a duplicate.
This pending-job map is in memory, bounded to 128 sanitized page URLs, and resets on restart.

The requested page path is sent to the lookup service: user information, query,
fragment and custom ports are discarded. Cache keys include the sanitized path,
so different services under the same government portal do not share results.
The cache contains at most 128 entries.
Responses are limited to 2 MiB and raster logo data to 128 KiB each. External logo
and source links are never fetched by this backend. Official-domain matching uses
the bundled public suffix list, including private suffixes. A missing domain match
alone never establishes impersonation: an affirmative brand claim must also be
present in upstream evidence (an explicit brand field, a fetched page site name
matching the brand or an alias, or an explicit statement in upstream reasoning
that this particular site claims/impersonates the brand). Reasoning recognition
is conservative: unrecognized wording remains BRAND_IDENTIFIED, and negative
statements or informational brand mentions are insufficient. The original bounded
reasoning is preserved for display regardless of normalized status. The adapter
keeps upstream official-site opinions separate from locally verified domain matches. An
independent deadline bounds how long inference callers wait, even when an upstream
peer trickles bytes. At most two daemon network operations can remain in flight;
while both are occupied, new lookups return `UNAVAILABLE` immediately.

Flutter receives everything through the existing U-PIG API and retains brand data
in scan history. Both prediction labels show a Vietnamese card with visible official domains,
aliases and original reasoning attributed to the lookup service, expandable sources,
a logo placeholder on failure, and a browser action for verification
sources. Lookup-failure wording reflects the actual model label. Existing Cubit reset and submission
behavior clears the previous result before another scan.

To run with the existing environments:

```powershell
# From upig_phase2_resume_8epoch; retain the configured .env.
python -m pip install -r requirements-dev.txt
python -m pytest
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

```powershell
# From flutter_pbl6; set only the U-PIG backend origin in Flutter .env/settings.
flutter pub get
flutter analyze
flutter test
flutter run
```

Change the lookup origin/path in backend `.env` and restart the backend to switch
services; no Python/Dart edits or Flutter rebuild are needed for that change.
The new tests stub network and detector behavior; the existing optional real-model
Flutter test remains opt-in with `RUN_LIVE_UPIG`. The Brand Lookup live smoke does
not establish end-to-end inference with the real checkpoints.

Verification on 2026-11-22: backend **57 passed**; Flutter **56 passed, 1 opt-in
live-model test skipped**; `flutter analyze` reported no issues. An audit of 85
Python/Dart source files found no lookup host literals.

Reasoning-display regression: the previously completed live WhatsApp job was
re-read without creating another lookup. Its original JSON now normalizes to
`SUSPECTED_IMPERSONATION`, and its reasoning is preserved unchanged. Nonofficial
domains display their domain badge even when a saved result has the older
`BRAND_IDENTIFIED` status. The UI no longer substitutes a generic insufficient-
evidence sentence for the service's reasoning.

Government-portal case: the adapter retains `is_official_site` as the service's
opinion, separately from the locally checked `domain_in_official_list`. Suffix
entries such as `.gov.br` remain visible but do not verify every subdomain as the
same brand. With `is_official_site=true` and no domain-list match, Flutter shows
“Dịch vụ tra cứu cho là chính thức” and “Chưa khớp danh sách tên miền chính thức”.
A real lookup of `https://www.gov.br/car/pt-br` returned Cadastro Ambiental Rural
(CAR) in 25.6 seconds with exactly this combination. This adapter smoke did not run
the real U-PIG checkpoints.

Files changed for this integration:

- Backend: `.env`, `.env.example`, `app/config.py`, `app/brand_lookup.py`,
  `app/service.py`, `tests/test_brand_lookup.py`, `tests/test_api.py`, `README.md`.
- Flutter under `lib/src/module/phishing/`: `domain/entity/brand_analysis.dart`,
  `domain/entity/prediction_result.dart`, `data/model/brand_analysis_dto.dart`,
  `data/model/prediction_response_dto.dart`, `presentation/widgets/brand_analysis_card.dart`,
  `presentation/pages/scan_result_page.dart`.
- Timeout follow-up: `cubit/scan_cubit.dart` and
  `presentation/widgets/scanning_progress_card.dart` under the same module.
- Flutter tests/dependencies: `test/brand_analysis_test.dart`, `pubspec.yaml`, `pubspec.lock`;
  generated URL-launcher registration in `linux/flutter/generated_plugin_registrant.cc`,
  `linux/flutter/generated_plugins.cmake`, `macos/Flutter/GeneratedPluginRegistrant.swift`,
  `windows/flutter/generated_plugin_registrant.cc`, `windows/flutter/generated_plugins.cmake`.
- Plan and verification ledger in the shared workspace:
  `docs/superpowers/plans/2026-11-22-brand-lookup.md`.

Backend HTTP for your **trained U-PIG** network (URL Transformer + URL numeric features, HTML Byte-CNN + 26 security features, MobileNetV3-Small screenshot encoder, typed relational graph). Derived from the uploaded U-PIG test script. It is **not** the older M1–M5 late-fusion model.

Two options for Flutter:

| Endpoint | Type | Behavior |
|---|---|---|
| `POST /api/v1/predict` | synchronous | URL-only branch, **no website fetch**, fast |
| `POST /api/v1/scans` | 202 + scan ID | Browser crawls a public website for HTML and screenshot, then runs the **same trained model** with available modalities |
| `GET /api/v1/scans/{scan_id}` | polling | `queued` / `running` / `completed` / `failed` |
| `GET /health` | health | Server & model readiness |
| `GET /ready` | readiness | 200 if model loaded, 503 if missing |
| `GET /api/v1/model` | model metadata | Mode thresholds, trained epoch, active device |
| `GET /docs` | Swagger UI | Interactive API documentation |

For a full scan, HTML and screenshots are **never invented**. If a site is blocked, unavailable, or cannot be captured, the server falls back to the URL-only branch with its **own trained validation threshold**, not a different model. Intermediate HTML/images live in a temporary directory and are deleted after inference. Inference uses the **entered URL**; `final_url` is returned separately (preserving the original preprocessing contract).

## 1. Checkpoints (required)

Your uploaded text file contains **code only**, not trained model weights. Copy all three files generated by your own training process here:

```text
upig_flutter_server/
  app/
  models/
    upig_phase1_best.pt           <- Phase 1: scaler + architecture metadata
    upig_phase2_resume_best.pt    <- Phase 2 Resume: best U-PIG weights
    decision_thresholds_val.json  <- Validation thresholds: url, url_html, url_image, full
  .env
  requirements.txt
  README.md
```

`UPIGDetector` verifies that Phase 1 and Phase 2 signatures match, that expected dimensions match, then loads weights with `strict=True`. Do **not** substitute the initial Phase 2 4-epoch checkpoint for the Resume checkpoint. **Only load trusted `.pt` files that you produced:** PyTorch checkpoint loading can execute untrusted pickle contents.

If weights are missing, the server still starts so `/docs` and `/health` work; inference endpoints return **503** until you supply the files and restart.

## 2. Run locally (Windows / PowerShell)

Install **Python 3.11 or 3.12** and run in the unzipped project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
Copy-Item .env.example .env
```

For GPUs, install a **matching PyTorch + torchvision CUDA build** for your drivers if the default installation is CPU-only. `UPIG_DEVICE=auto` uses CUDA when PyTorch reports it available, otherwise CPU. If you see a torchvision/PyTorch binary mismatch, reinstall a compatible pair from [official PyTorch instructions](https://pytorch.org/get-started/locally/).

If you use macOS/Linux instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
cp .env.example .env
```

First start safely on localhost:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open **http://127.0.0.1:8000/docs**. Before you expose the backend on a private LAN, put a random API key in `.env` (`API_KEY=...`) and restart with:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Use **one** Uvicorn worker: the in-memory scan queue belongs to that process, and the model is loaded once in it. Use a firewall to allow only trusted LAN clients. Do not expose a URL-fetching development server on the public internet.

## 3. Example API calls

URL-only, no internet crawl:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: REPLACE_WITH_YOUR_API_KEY" \
  -d '{"url":"https://example.org"}'
```

Expected **shape only**, not a real prediction:

```json
{
  "url": "https://example.org",
  "prediction": "BENIGN",
  "phishing_probability": 0.12,
  "threshold": 0.5,
  "mode": "url",
  "features_used": {"url": true, "html": false, "screenshot": false},
  "elapsed_ms": 50,
  "final_url": null,
  "http_status": null,
  "html_status": "NOT_REQUESTED",
  "screenshot_status": "NOT_REQUESTED",
  "crawl_attempts": 0,
  "warning": null
}
```

`prediction`, `probability`, `threshold`, `elapsed_ms` above are **illustrative placeholders only**; the real outputs come from your checkpoints.

Full URL+HTML+image scan:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/scans \
  -H "Content-Type: application/json" \
  -H "X-API-Key: REPLACE_WITH_YOUR_API_KEY" \
  -d '{"url":"https://example.org"}'
```

Returns HTTP **202** with `scan_id` and `status: queued` (may already have transitioned to running). Then poll:

```bash
curl http://127.0.0.1:8000/api/v1/scans/PASTE_SCAN_ID \
  -H "X-API-Key: REPLACE_WITH_YOUR_API_KEY"
```

When completed, read `result.prediction`, `result.phishing_probability`, `result.threshold`, `result.mode`, `result.features_used`, `result.html_status`, `result.screenshot_status` and `result.final_url`.

- `mode = full`: URL + valid HTML + valid screenshot.
- `mode = url_html`: URL + HTML, screenshot missing.
- `mode = url_image`: URL + screenshot, HTML missing.
- `mode = url`: URL only.

The numerical output is a **model score**, not a guarantee that a website is safe. If the crawler is blocked by CAPTCHA, rate limits, or anti-bot measures, expect lower-information modes. The server does not log into sites, fill forms, or submit credentials.

## 4. Connect Flutter later

Copy `example_flutter.dart` into your Flutter app and add the `http` dependency to `pubspec.yaml`. Call `UPIGApi(baseUrl: 'http://...:8000', apiKey: '...').scanFull(url)` to poll automatically; `predictUrlOnly(url)` skips fetching the website.

| Client | Backend address (development) |
|---|---|
| Flutter Windows / Web on the same PC | `http://127.0.0.1:8000` |
| Android Emulator | `http://10.0.2.2:8000` |
| Physical phone on the same Wi-Fi | `http://<LAN IPv4 address of your PC>:8000` |

Find your PC's private LAN IPv4 address using `ipconfig` on Windows. Configure the server firewall and LAN API key. Native Flutter clients do **not** need CORS; for Flutter Web, set `CORS_ORIGINS` in `.env` to the development origin. For Android debug builds over plain HTTP, you may need to enable cleartext traffic in your debug Android manifest. Use **HTTPS** outside a trusted local network.

**Note:** A key hardcoded in a distributed Flutter application can be extracted. For public deployment, use real user authentication, HTTPS, rate limiting and a separate restricted browser-capture worker.

## 5. Safety and operations

This API visits **untrusted third-party web pages**. Application guards reject non-public IPs and local hostnames, check DNS for the entered URL and each browser/fallback request, reject nonstandard network ports and unsafe redirects, cap requests, disable WebSockets (where supported), and create fresh browser contexts without personal cookies. Those guards are **not sufficient for public internet deployment** because DNS rebinding and browser networking can bypass application-layer checks. Isolate the crawler in a separate sandbox/container/VM with an egress firewall forbidding private/loopback/link-local ranges, and restrict access to the API. Do not run a real phishing URL in a browser profile with personal credentials. Never use `--no-sandbox` for Chromium.

The in-memory queue allows **one full scan at a time** and at most `MAX_PENDING_SCANS` active/queued requests. Job metadata expires after `JOB_TTL_SECONDS`; restarting the server clears jobs. Use a durable queue (Redis/Celery) only if you later need multiple server instances, long-term history, cancellation, or scale-out.

This bundle does **not** include your model weights and so cannot independently demonstrate real predictive accuracy. It was syntax-checked and tested with a fake detector; a real end-to-end accuracy check requires the three genuine checkpoints and a working browser installation.

## 6. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## 7. Optional Kaggle notebook (temporary remote demo)

`kaggle_run_upig_server.ipynb` is included if you want to try the server on Kaggle T4. Upload `upig_flutter_server.zip` **plus all three checkpoints** to Kaggle notebook inputs, enable Internet, and optionally configure Kaggle secret `NGROK_AUTHTOKEN` to give Flutter a temporary HTTPS tunnel. This is not a stable or production-safe hosting architecture; the notebook terminates when Kaggle ends the session. The package runs locally without Kaggle as shown above.

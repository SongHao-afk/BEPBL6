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
# From bepbl6; retain the configured .env.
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
| `"explain": true` in the body of `predict` or `scans` | optional | Adds `result.xai`: exact node/relation Shapley, Integrated Gradients (top features and text regions), signed Grad-CAM summary and RAG query candidates, computed on the same HTML and screenshot that were scored (about 1-2 s more). Off by default; the app sends it for Full Scans |
| `GET /api/v1/scans/{scan_id}/explanation` | JSON | Vietnamese explanation of a scan sent with `"explain": true` (result field `explanation_url`), written from `result.xai` as soon as the scan completes. `status`: `queued` / `running` (explanation readable, sources still being looked up), `completed` (see `explanation.sources_status`) or `unavailable` (`reason`, no usable XAI). Sources need `RAG_EXPLAIN_URL` |
| `GET /api/v1/scans/{scan_id}/screenshot` | image/jpeg | The 1440x900 viewport the crawler captured (result field `screenshot_url`); kept in memory for `JOB_TTL_SECONDS`, newest 50 scans, 404 after that |
| `GET /health` | health | Server & model readiness |
| `GET /ready` | readiness | 200 if model loaded, 503 if missing |
| `GET /api/v1/model` | model metadata | Mode thresholds, trained epoch, active device |
| `GET /docs` | Swagger UI | Interactive API documentation |

For a full scan, HTML and screenshots are **never invented**. If a site is blocked, unavailable, or cannot be captured, the server falls back to the URL-only branch with its **own trained validation threshold**, not a different model. Intermediate HTML/images live in a temporary directory and are deleted after inference. Inference uses the **entered URL**; `final_url` is returned separately (preserving the original preprocessing contract).

## Brand Knowledge Base (BKB) and review

The backend keeps the BKB itself, in `BKB_DIR` (default `data/bkb`, not in git), in the brand-folder format of
`data_bkb_v0006_embedded`:

```
data/bkb/
├── brands/<slug>__lookup-<id>/   brand.json, embedding_input.json, provenance.json, logos/
├── manifest.json                 list of brand folders and counts
├── index.json                    names, aliases and domains of every brand (built by the import tool)
└── proposals/<id>/               brands Brand Lookup found that are NOT in the BKB: proposal.json, logos/
```

The BKB (`data/bkb`, 9,533 brands, about 630 MB) is committed in this repository, so a clone already has it;
`proposals/` is not committed. Approving a brand changes files under `data/bkb` on that machine: commit them
there, or `git pull` may stop on a conflict.

To build `data/bkb` from another BKB folder (hard links on the same drive, so no extra disk space; `--copy` copies instead):

```powershell
python tools\import_bkb.py D:\path\to\data_bkb_v0006_embedded      # into data\bkb, then builds index.json
python tools\import_bkb.py --reindex                                 # rebuild index.json only
```

Pipeline for every Brand Lookup (the BKB loads in the background at startup; without a BKB everything
works as before and `brand_analysis.bkb` is null):

1. `BKBStore.candidates(url)` picks at most 8 BKB brands that may be the site's brand: brands that list the
   URL's domain, then brands whose name or alias appears in the address.
2. The lookup request becomes `{"url": ..., "bkb_candidates": [{brand_id, name, aliases, domains, reason}]}`;
   the lookup service (backend_chat) puts them in its ChatGPT question and answers with a `bkb` block.
3. The answer is checked against the whole BKB: an upstream `IN_BKB` is accepted only for a brand id the BKB
   has; otherwise the brand name and official domains are compared with every brand.
4. `brand_analysis.bkb` = `{status, brand_id, brand_name, matched_by, domain_in_bkb, domains, logos, proposal_id}`
   with `status` `IN_BKB`, `NOT_IN_BKB` or `UNKNOWN` (no brand found). `domain_in_bkb` says whether the scanned
   URL's own domain is one of that BKB brand's domains.
5. `NOT_IN_BKB` stores a proposal (name, aliases, official domains, logos already downloaded by the lookup
   service, sources, the URL seen). The same brand seen again only adds an observation.

A reviewer then approves or rejects it (web app, admin page **BKB Review**). Approving writes a new
`brands/<slug>__lookup-<id>/` folder with `brand.json` in the same 16 keys as the existing brands
(`schema_version` 5, `domain_evidence` with `source_kind: MANUAL_REVIEW`), `embedding_input.json`,
`provenance.json` (who/when/which proposal) and the chosen logos, and adds the brand to `manifest.json` and
`index.json`. The id is `lookup:Q<wikidata id>` when the reviewer gives one, else `lookup:NEW<12 hex>`.
The new brand is used by the next lookup right away. Logo embeddings are not computed here.

All routes need `X-API-Key`; the proposal routes (list, one proposal, approve, reject) also need an admin token
in `X-Admin-Token`:

| Method | Route | Purpose |
|---|---|---|
| POST | `/api/v1/admin/login` | `{"username", "password"}` -> `{token, expires_at, username}`; 401 when wrong, 429 after 5 wrong sign-ins in 5 minutes |
| GET | `/api/v1/admin/me` | checks an admin token |
| GET | `/api/v1/bkb` | availability, number of brands, pending proposals (also in `/health`) |
| POST | `/api/v1/bkb/check` | `{"url", "texts": []}` -> BKB candidates for a URL, nothing is fetched |
| GET | `/api/v1/bkb/brands?q=` | search by name, alias or domain |
| GET | `/api/v1/bkb/brands/{brand_id}`, `.../logos/{n}` | a brand's `brand.json`, its logos |
| GET | `/api/v1/bkb/proposals?state=PENDING\|APPROVED\|REJECTED\|ALL` | proposals, newest first |
| GET | `/api/v1/bkb/proposals/{id}`, `.../logos/{file}` | one proposal, its logos |
| POST | `/api/v1/bkb/proposals/{id}/approve` | optional edits: `lookup_name`, `aliases`, `all_legitimate_domains`, `official_websites`, `wikidata_qid`, `logos`, `note`, `force` |
| POST | `/api/v1/bkb/proposals/{id}/reject` | `{"reason"}` |

Approve answers 409 with `detail.conflicts` when the BKB already has a brand with the same name or domain;
`force: true` adds it anyway.

Only the admin can review. There is one admin account: `ADMIN_USERNAME` (default `admin`) and
`ADMIN_PASSWORD_HASH`, a salted PBKDF2-SHA256 hash; the password itself is stored nowhere. Without
`ADMIN_PASSWORD_HASH` the built-in default hash is used; set your own with `python -m app.admin`, which asks for
the password and prints the line for `.env`. A token lasts 8 hours (`ADMIN_SESSION_SECONDS`) and is signed with
`ADMIN_TOKEN_SECRET`; when that is empty a new secret is made at every start, so admins sign in again after a
restart. In the web app the admin signs in at `/admin`.
Tests: `tests/test_bkb.py`.

## Copy of every scan in Google Drive

With `DRIVE_ARCHIVE_URL` set, every finished scan (`POST /api/v1/scans`) is also stored in a Google Drive folder, one
sub-folder per scan named `<UTC time>_<host>_<PHISHING|BENIGN>_<scan id>`:

- `data.txt`: scan id, time, URL, the prediction and score, which inputs were used, the brand lookup and BKB check,
  the Vietnamese explanation's headline and signs, then the whole result as JSON (without the XAI arrays and logos);
- `screenshot.jpg`: the page as the crawler captured it, when there is one.

Drive is written through an Apps Script web app the folder's owner deploys once, so the backend keeps no Google
credentials: follow the steps at the top of `tools/drive_archive.gs`, then set `DRIVE_ARCHIVE_URL` (the web app URL)
and `DRIVE_ARCHIVE_TOKEN` (the `TOKEN` chosen in the script) in `.env` and restart. Uploads run on their own thread
and never delay or fail a scan; `/health` shows `drive_archive: {enabled, saved, failed, last_error}`. Synchronous
`/api/v1/predict` calls are not archived. Everyone's scanned URLs and screenshots end up in that folder, so share it
only with people who should see them.

## 1. Checkpoint (required)

The backend runs **U-PIG v7-HTMLBIASED** (`upig-v7-htmlbiased-xai`) by default, trained by the Kaggle
notebook `upig_v7_htmlbiased_train.ipynb`. v6-HTMLFIRST, v8-HTMLWEIGHTED and v5-XAI load when `MODELS_DIR`
points at their folder (see [Which version](#which-version)). Each model version has its own folder:

```text
bepbl6/
  app/
    upig_model.py      <- UPIGDetector (picks the version from the checkpoint in MODELS_DIR) + crawler capture rules
    upig_v6_xai.py     <- VERBATIM copy of cell 3 of upig_v6_htmlfirst_train.ipynb
    upig_v7_xai.py     <- VERBATIM copy of cell 3 of upig_v7_htmlbiased_train.ipynb
    upig_v8_xai.py     <- VERBATIM copy of cell 3 of upig_v8_htmlweighted_train.ipynb
    upig_v5_xai.py     <- VERBATIM copy of cell 3 of trainkientrucmoicoxai.ipynb
  models/
    xaiv6/   (MODELS_DIR=models/xaiv6)  from upig_v6_htmlfirst_results.zip
      upig_v6_htmlfirst_best.pt   <- required: weights, hparams (incl. screenshot caps), scalers, VAL thresholds
      thresholds_from_val.json    <- optional copy of the checkpoint thresholds (checked for equality)
      stage_a_text_best.pt        <- URL+HTML-only ablation checkpoint (not loaded by the API)
      experiment_summary.json, summary_tables.txt, training_history.csv, metrics_*.csv  <- training reports
    xaiv7/   (default, MODELS_DIR=models/xaiv7)  upig_v7_htmlbiased_best.pt + reports, from upig_v7_htmlbiased_results.zip
    xaiv8/   (MODELS_DIR=models/xaiv8)  upig_v8_htmlweighted_best.pt + reports, from upig_v8_htmlweighted_results.zip
    xaiv5/   (MODELS_DIR=models/xaiv5)
      upig_v5_xai_best.pt, thresholds_from_val.json
    xaiv3/   old v3 phase1/phase2 files, kept for reference only: no loader reads them
```

One `.pt` file is enough: the notebook stores the per-mode thresholds (`url`, `url_html`,
`url_image`, `full`) and the URL/HTML scalers inside the checkpoint. `UPIGDetector` loads it with
`torch.load(weights_only=True)`, checks the architecture tag, scaler shapes and thresholds, then loads the
weights with `strict=True`. If `thresholds_from_val.json` is present and differs from the checkpoint,
loading fails, because the two files would come from different runs. Do not edit the
`app/upig_v*_xai.py` files: `tests/test_source_contract.py` checks that they are byte-identical to the training modules.

What v6, v7 and v8 change in the response: the screenshot only adds a bounded adjustment to the URL+HTML logit. The
caps are stored in the checkpoint. v6 has `visual_cap_html = 0`, so **with v6 the screenshot does not change the
decision when HTML is captured** (`full` gives the same probability as `url_html`); it still matters when HTML is
missing (`url_image`, cap 5). In v7 and v8 the cap is 3, so the screenshot always counts. Scan results add `text_probability` / `text_threshold`
(URL+HTML alone) and `screenshot_effect` (`adjustment_logit`, `cap_logit`, `changed_label`, and the screenshot
CNN's own `image_only_probability`). The crawler already captures what v6, v7 and v8 expect:
a 1440x900 viewport at device scale 1, not the full page.

Check the bundle after copying it:

```powershell
python tools/verify_model_bundle.py                # MODELS_DIR (default models/xaiv7)
python tools/verify_model_bundle.py models/xaiv6   # another folder
```

If the checkpoint is missing, the server still starts so `/docs` and `/health` work; inference endpoints
return **503** until you supply the file and restart.

The probability is the raw sigmoid output (`probability_calibrated: false` in `/api/v1/model`); compare it
with the returned per-mode `threshold`, not with 0.5.

### Which version

v6, v7 and v8 were trained and tested on the same split (7,733 TEST pages, thresholds from VAL). Scored the way
`/api/v1/scans` does it, with every input each page has:

| TEST | v6 | v7 | v8 |
|---|---|---|---|
| F1, all pages | 93.85% | **94.48%** | 94.34% |
| F1, pages with HTML and screenshot (4,116) | 92.56% | **94.11%** | 93.35% |
| ROC-AUC, all pages | 0.9857 | **0.9888** | 0.9874 |
| Missed phishing / false alarms | 208 / 248 | **176** / 234 | 209 / **208** |

v7 beats v6 on pages with a screenshot (paired by page: 158 only v7 gets right, 102 only v6; F1 +1.55 points, 95%
interval by domain +0.63 to +2.49). v7 and v8 are too close to separate on this TEST set. Thresholds and scores of
different versions are not comparable: v7 and v8 are temperature-calibrated. v7 is the default since 2026-12-16.

Known weakness of v7: sign-in pages of well-known sites. On 31 legitimate pages captured with this crawler on
2026-12-16 (hand-picked, about half of them sign-in pages) the false alarms were v6 4, v7 7, v8 5. v7 flagged the
GitHub, Instagram, Google and Bitbucket sign-in pages, each pushed up by the screenshot. The sample is too small to rank
the versions, but TEST has only 27 legitimate sign-in pages with a screenshot (wrong: v6 2, v7 5, v8 7), so its
overall numbers say little about this case.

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

### Postman: the same flow as the phone app

Import `postman/UPIG_v5_local.postman_collection.json` (Postman → Import). The folder
**Luồng như app điện thoại** calls the endpoints in the app's order (`phishing_api.dart`, `scan_cubit.dart`):

1. `GET /health`
2. `GET /api/v1/model`
3. `POST /api/v1/scans` with `{"url": "{{targetUrl}}"}`: full scan (URL + HTML + screenshot); the script stores `scan_id`
4. `GET /api/v1/scans/{{scan_id}}`: asked again every 2 seconds until `completed` or `failed`, up to 5 minutes

Set the page to test in the collection variable `targetUrl`; `baseUrl` defaults to `http://127.0.0.1:8000`
and `apiKey` stays empty for local runs (the header is sent only when it has a value, like the app).
Right-click the folder → **Run folder** to run the whole flow; step 4 repeats itself until the scan ends.
When sending by hand, send step 4 again until `status` is `completed`. The result table is in the
**Visualize** tab of step 4's response. `/api/v1/predict` (URL only, not used by the app) is in the folder
**Thêm (app không dùng)** for comparison.

To see the XAI, send step 3 with `{"url": "{{targetUrl}}", "explain": true}`; the completed result then has a
`xai` object (`decision` = URL+HTML decision and screenshot effect, `nodes` / `relations` = Shapley,
`top_features` / `top_text_regions` = Integrated Gradients, `gradcam`, `retrieval_queries`). All scores are
phishing-logit units (> 0 toward PHISHING). Shapley, readout terms and IG are separate views: do not add them.

### Vietnamese explanation (XAI + RAG)

A scan sent with `"explain": true` also gets an explanation for ordinary users. The model decides first; the
explanation only describes what that decision relied on:

1. `app/evidence.py` looks for signs a reader would recognise (`app/concepts.py`: abused domain ending, brand name in
   a foreign address, password or card request, promised profit, pressure, Telegram/WhatsApp/Zalo links...). These
   rules only give a name to parts of the page; they never change the verdict or the score.
2. Each named part is taken out of the model input and the same checkpoint scores the page again, for every
   combination of the named parts (exact Shapley, in logits). A sign is a *reason* only when removing it moves the score
   by at least 0.5 logit in the direction of the verdict; the others are listed as "also on this page".
3. `app/explanation.py` writes the Vietnamese text (`upig-explanation-v2`: `headline`, `level`, `reasons`, `facts`,
   `advice`, `if_harmed`, and the numbers in `technical`). If no named sign explains the verdict, it says so.
4. With `RAG_EXPLAIN_URL` set (for example `http://127.0.0.1:8001`, the RAGCLAUDE demo started with
   `python scripts/run_chat_demo.py --port 8001`), a background worker asks `POST {RAG_EXPLAIN_URL}/api/explain` one
   fixed question per sign (`upig-rag-request-v2`; no page text, address or verdict is sent). Each answer is one
   sentence of a public document, its link and a translation by `qwen2.5:3b-instruct`.

The explanation is readable as soon as the scan completes (`sources_status: "pending"`); the sources follow. Without
RAG, or when it fails, the explanation stays and `sources_status` is `"unavailable"`. Explanations live in memory with
their scan (`JOB_TTL_SECONDS`). The backend and the RAG service must run the same contract version: restart both after
an update. `tests/test_evidence.py` checks the measurement on random weights, not whether a sign is meaningful.

RAG on another machine: start it with `python scripts/run_chat_demo.py --host 0.0.0.0 --port 8001` and put a
random secret in `RAGCLAUDE/.env` as `RAG_API_KEY` (for example `python -c "import secrets;print(secrets.token_urlsafe(32))"`).
Here, set `RAG_EXPLAIN_URL=http://<RAG machine IP>:8001` and `RAG_EXPLAIN_API_KEY=<the same secret>`. The RAG demo
answers other machines only with that key (401/403 otherwise); its own machine needs none. Allow Python through
the Windows firewall on the RAG machine when asked, and keep both machines on the same network.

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

This API visits **untrusted third-party web pages**. Application guards reject non-public IPs and local hostnames, check DNS for the entered URL and each browser/fallback request, reject nonstandard network ports and unsafe redirects, cap requests, send every browser connection through a local proxy that refuses non-public addresses and every WebSocket, including those of Web Workers (WebRTC may not send UDP past it), stop a browser capture that exceeds 2 x (navigation timeout + 30 s) with the status `BROWSER_TIMEOUT`, end the HTML-only fallback after 3 x its read timeout in total (status `REQUEST_TIMEOUT`), and create fresh browser contexts without personal cookies. Those guards are **not sufficient for public internet deployment** because DNS rebinding and browser networking can bypass application-layer checks. Isolate the crawler in a separate sandbox/container/VM with an egress firewall forbidding private/loopback/link-local ranges, and restrict access to the API. Do not run a real phishing URL in a browser profile with personal credentials. Never use `--no-sandbox` for Chromium.

The in-memory queue allows **one full scan at a time** and at most `MAX_PENDING_SCANS` active/queued requests. Job metadata expires after `JOB_TTL_SECONDS`; restarting the server clears jobs. Use a durable queue (Redis/Celery) only if you later need multiple server instances, long-term history, cancellation, or scale-out.

This bundle does **not** include your model weights and so cannot independently demonstrate real predictive accuracy. It was syntax-checked and tested with a fake detector; a real end-to-end accuracy check requires the three genuine checkpoints and a working browser installation.

## 6. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## 7. Optional Kaggle notebook (temporary remote demo)

`kaggle_run_upig_server.ipynb` is included if you want to try the server on Kaggle T4. Upload `upig_flutter_server.zip` **plus all three checkpoints** to Kaggle notebook inputs, enable Internet, and optionally configure Kaggle secret `NGROK_AUTHTOKEN` to give Flutter a temporary HTTPS tunnel. This is not a stable or production-safe hosting architecture; the notebook terminates when Kaggle ends the session. The package runs locally without Kaggle as shown above.

"""Optional, bounded brand enrichment. Never changes a U-PIG decision."""
from __future__ import annotations

import base64
import copy
import ipaddress
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
import tldextract

from .config import Settings

log = logging.getLogger(__name__)
# Bundled PSL only: normalization must not make extra network requests.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                               include_psl_private_domains=True)
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_LOGO_BYTES = 128 * 1024
MAX_CACHE_ENTRIES = 128
# A timed-out socket may still be active in requests. Bound those operations
# globally, and use daemon threads so they cannot block application shutdown.
_NETWORK_SLOTS = threading.BoundedSemaphore(2)


def _text(value, limit=2000):
    return value.strip()[:limit] or None if isinstance(value, str) else None


def _host(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value if '://' in value else '//' + value)
        host = (parsed.hostname or '').rstrip('.').encode('idna').decode('ascii').lower()
        if parsed.username or parsed.password or not host or len(host) > 253:
            return None
        if not re.fullmatch(r'[a-z0-9.-]+', host):
            return None
        if any(not label or label.startswith('-') or label.endswith('-') or len(label) > 63
               for label in host.split('.')):
            return None
        return host
    except (ValueError, UnicodeError):
        return None


def _public_link(value):
    """Links are displayed by Flutter, never fetched by this backend."""
    if not isinstance(value, str) or len(value) > 2048:
        return None
    try:
        parsed = urlsplit(value)
        host = _host(value)
        if parsed.scheme not in ('http', 'https') or not host or '.' not in host:
            return None
        try:
            if not ipaddress.ip_address(host).is_global:
                return None
        except ValueError:
            if host.endswith(('.local', '.localhost', '.internal')):
                return None
        port = parsed.port
        netloc = host + (f':{port}' if port else '')
        # Discard query/fragment to avoid exposing token-bearing links.
        return urlunsplit((parsed.scheme, netloc, parsed.path or '/', '', ''))
    except ValueError:
        return None


def _items(value):
    return value[:20] if isinstance(value, list) else []


def _logo(value):
    if not isinstance(value, dict):
        return None
    result = {'verified': value.get('verified') is True}
    url = _public_link(value.get('final_url')) or _public_link(value.get('url'))
    if url:
        result['url'] = url
    uri = value.get('data_uri')
    if isinstance(uri, str) and len(uri) <= MAX_LOGO_BYTES * 4 // 3 + 100:
        match = re.fullmatch(r'data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=]+)', uri)
        if match:
            try:
                decoded = base64.b64decode(match[2], validate=True)
                if len(decoded) <= MAX_LOGO_BYTES:
                    result.update(data_uri=uri, content_type=match[1])
            except ValueError:
                pass
    return result if 'url' in result or 'data_uri' in result else None


def _reasoning_has_brand_claim(reasoning, hostname, brand):
    """Recognize explicit upstream claims about this site, not mere brand mentions.

    Unknown wording remains BRAND_IDENTIFIED; the original reasoning is always
    returned for display. This is evidence reported by the lookup service, not
    a new independent phishing decision.
    """
    if not reasoning or not brand:
        return False
    subject = (r'(?:' + re.escape(hostname) +
               r'|(?:website|trang(?: web)?|site|page)\s+(?:này|this))')
    claim = (r'(?:tự nhận diện (?:bằng|với) thương hiệu|tự xưng là|giả mạo|mạo danh'
             r'|impersonates?|claims to (?:be|represent)|presents itself as)')
    pattern = re.compile(subject + r'\s+(?:(?:đang|có dấu hiệu)\s+)?' + claim +
                         r'\s+[\"“\']?' + re.escape(brand) + r'(?!\w)', re.IGNORECASE)
    for sentence in re.split(r'(?<=[.!?;])\s+|\n', reasoning):
        for match in pattern.finditer(sentence):
            prefix = sentence[:match.start()]
            if not re.search(r'\b(?:không|chưa|not|no|without|cannot)\b', prefix, re.IGNORECASE):
                return True
    return False


def normalize_brand(data: dict, hostname: str) -> dict:
    brand = _text(data.get('brand_name'), 200)
    domains = []
    for item in _items(data.get('official_domains')):
        if not isinstance(item, str):
            continue
        wildcard = item.strip().startswith('.')
        host = _host(item.strip().lstrip('.'))
        if host:
            value = ('.' if wildcard else '') + host
            if value not in domains:
                domains.append(value)
    # Keep suffix-style entries for display, but never promote an entire public
    # suffix (e.g. .gov.br) into proof that every site beneath it is this brand.
    match_domains = [d.lstrip('.') for d in domains if _extract(d.lstrip('.')).domain]
    # Do not trust upstream booleans for another host or compare raw suffix strings.
    official = any(hostname == d or (hostname.endswith('.' + d)
                   and _extract(hostname).top_domain_under_public_suffix
                   == _extract(d).top_domain_under_public_suffix) for d in match_domains)
    upstream_official = data.get('is_official_site')
    if not isinstance(upstream_official, bool):
        upstream_official = None
    claimed = _text(data.get('claimed_brand'), 200)
    page = data.get('page') if isinstance(data.get('page'), dict) else {}
    claimed = claimed or _text(page.get('claimed_brand'), 200)
    evidence = bool(brand and claimed and claimed.casefold() == brand.casefold())
    reasoning = _text(data.get('reasoning'))
    evidence = evidence or _reasoning_has_brand_claim(reasoning, hostname, brand)
    if brand and page.get('fetched') is True:
        # Exact site identity is a claim; an article title mentioning a brand
        # is not. Upstream official-site flags and domain absence are insufficient.
        identities = [brand] + [text for item in _items(data.get('aliases'))
                                if (text := _text(item, 200))]
        site_name = _text(page.get('site_name'), 200)
        evidence = evidence or bool(site_name and any(site_name.casefold() == name.casefold()
                                                       for name in identities))
    status = 'UNKNOWN'
    if brand:
        status = 'OFFICIAL_DOMAIN' if official else (
            'SUSPECTED_IMPERSONATION' if evidence and match_domains and upstream_official is not True
            else 'BRAND_IDENTIFIED')
    confidence = _text(data.get('confidence'), 30)
    if confidence not in ('HIGH', 'MEDIUM', 'LOW'):
        confidence = None
    return {
        'status': status, 'brand_name': brand,
        'organization': _text(data.get('organization'), 300),
        'description': _text(data.get('description')),
        'confidence': confidence,
        'registered_domain': _extract(hostname).top_domain_under_public_suffix or hostname,
        # Preserve the service's opinion separately from the actual domain match.
        'is_official_site': True if official else (upstream_official if upstream_official is not None
                                                   else False if match_domains else None),
        'domain_in_official_list': official,
        'aliases': [t for item in _items(data.get('aliases')) if (t := _text(item, 200))],
        'official_domains': domains,
        'logos': [logo for item in _items(data.get('logos'))[:3] if (logo := _logo(item))],
        'reasoning': reasoning,
        'sources': [link for item in _items(data.get('sources')) if (link := _public_link(item))],
    }


class BrandLookupClient:
    def __init__(self, config: Settings, session=None, bkb=None):
        self.config = config
        self.bkb = bkb  # app.bkb.BKBStore or None
        self._session = session
        self._cache = OrderedDict()
        self._pending_jobs = OrderedDict()
        self._cache_lock = threading.Lock()
        self.endpoint = None
        if not config.brand_lookup_enabled:
            return
        try:
            base = urlsplit(config.brand_lookup_base_url)
            path = urlsplit(config.brand_lookup_api_path)
            if (base.scheme not in ('http', 'https') or not base.hostname
                    or base.username or base.password or base.query or base.fragment
                    or not config.brand_lookup_api_path or path.scheme or path.netloc
                    or path.query or path.fragment):
                raise ValueError('Invalid lookup configuration')
            self.endpoint = urljoin(config.brand_lookup_base_url.rstrip('/') + '/',
                                    config.brand_lookup_api_path)
        except ValueError:
            log.warning('Brand Lookup skipped: check BRAND_LOOKUP_BASE_URL and BRAND_LOOKUP_API_PATH')

    @property
    def available(self):
        return bool(self.endpoint)

    def _request(self, session, method, url, deadline, retries, **kwargs):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.Timeout()
            try:
                with session.request(method, url, timeout=min(remaining, self.config.brand_lookup_http_timeout_seconds), stream=True,
                                     allow_redirects=False, **kwargs) as response:
                    if response.status_code in (408, 429, 500, 502, 503, 504):
                        raise requests.ConnectionError('Temporary upstream failure')
                    if not 200 <= response.status_code < 300:
                        raise ValueError('Upstream HTTP error')
                    chunks, size = [], 0
                    for chunk in response.iter_content(chunk_size=16384):
                        size += len(chunk)
                        if size > MAX_JSON_BYTES or time.monotonic() >= deadline:
                            raise ValueError('Lookup response limit exceeded')
                        chunks.append(chunk)
                    data = json.loads(b''.join(chunks))
                    if not isinstance(data, dict):
                        raise ValueError('Expected JSON object')
                    return data
            except (requests.Timeout, requests.ConnectionError):
                if retries[0] <= 0:
                    raise
                retries[0] -= 1

    def _bkb_ready(self):
        return self.bkb is not None and self.bkb.ready

    def _bkb_check(self, data: dict, result: dict, url: str):
        """Is the brand the lookup found in our BKB? If not, leave a proposal for a reviewer.

        The lookup service's own answer (data['bkb']) is accepted only for a brand id our BKB has; the
        name and official domains are then compared with the whole BKB, not just the candidates sent.
        """
        if not self._bkb_ready():
            return None
        info = {'status': 'UNKNOWN', 'brand_id': None, 'brand_name': None, 'matched_by': None,
                'domain_in_bkb': None, 'domains': [], 'logos': 0, 'proposal_id': None}
        try:
            if not result.get('brand_name'):
                return info
            upstream = data.get('bkb') if isinstance(data.get('bkb'), dict) else {}
            entry, matched_by = None, None
            if upstream.get('status') == 'IN_BKB' and upstream.get('brand_id') in self.bkb.brands:
                entry = self.bkb.brands[upstream['brand_id']]
                matched_by = upstream.get('matched_by') if upstream.get('matched_by') in ('chatgpt', 'domain', 'name') else 'chatgpt'
            else:
                found = self.bkb.match(result['brand_name'], result.get('aliases'),
                                       [d.lstrip('.') for d in result.get('official_domains') or []])
                if found:
                    entry, matched_by = found
            if entry:
                info.update(status='IN_BKB', brand_id=entry['id'], brand_name=entry['name'], matched_by=matched_by,
                            domain_in_bkb=self.bkb.domain_belongs(entry['id'], url),
                            domains=entry['domains'][:10], logos=entry['logos'])
            else:
                proposal = self.bkb.propose(result, url, data.get('logos'), self.bkb.candidates(url))
                info.update(status='NOT_IN_BKB', proposal_id=proposal['id'])
        except Exception as exc:
            log.warning('BKB check failed (%s)', type(exc).__name__)
        return info

    def lookup(self, url: str):
        """Wait synchronously, with an absolute budget even for a trickling peer."""
        if not self.available:
            return {'status': 'UNAVAILABLE'}
        if not _NETWORK_SLOTS.acquire(blocking=False):
            log.warning('Brand Lookup unavailable (network slots busy)')
            return {'status': 'UNAVAILABLE'}
        finished = threading.Event()
        result = {}
        deadline = time.monotonic() + self.config.brand_lookup_timeout_seconds
        log.info('Brand Lookup started; worker wait budget %.0fs', self.config.brand_lookup_timeout_seconds)

        def run():
            try:
                result['value'] = self._lookup(url, deadline)
            finally:
                _NETWORK_SLOTS.release()
                finished.set()

        try:
            threading.Thread(target=run, daemon=True, name='upig_brand_lookup').start()
        except Exception:
            _NETWORK_SLOTS.release()
            return {'status': 'UNAVAILABLE'}
        if not finished.wait(timeout=self.config.brand_lookup_timeout_seconds):
            log.warning('Brand Lookup wait expired after %.0fs; pending job can be resumed on retry',
                        self.config.brand_lookup_timeout_seconds)
            return {'status': 'UNAVAILABLE'}
        return result.get('value', {'status': 'UNAVAILABLE'})

    def _lookup(self, url: str, deadline: float):
        if not self.available:
            return {'status': 'UNAVAILABLE'}
        try:
            parsed = urlsplit(url)
            # Keep the requested page; discard credentials, query and fragment.
            hostname = _host(parsed.hostname)
            if parsed.scheme not in ('http', 'https') or not hostname:
                raise ValueError('Invalid input URL')
            lookup_key = urlunsplit((parsed.scheme, hostname, parsed.path or '/', '', ''))
            with self._cache_lock:
                cached = self._cache.get(lookup_key)
                if cached and cached[0] > time.monotonic():
                    self._cache.move_to_end(lookup_key)
                    return copy.deepcopy(cached[1])
                self._cache.pop(lookup_key, None)
                pending = self._pending_jobs.get(lookup_key)
                if pending and pending[0] <= time.monotonic():
                    self._pending_jobs.pop(lookup_key, None)
                    pending = None
            # A fresh Session per lookup prevents cross-thread cookies and ambient .netrc auth.
            session = self._session or requests.Session()
            session.trust_env = False
            try:
                retries = [1]
                if pending:
                    data = {'id': pending[1], 'status': 'pending'}
                    log.info('Brand Lookup resuming job %s', pending[1])
                else:
                    # The lookup service gets the BKB brands that may be this site's brand, and says
                    # which one it is, if any.
                    payload = {'url': lookup_key}
                    if self._bkb_ready():
                        payload['bkb_candidates'] = self.bkb.candidates(lookup_key)
                    data = self._request(session, 'POST', self.endpoint, deadline, retries, json=payload)
                polls = 0
                previous_status = None
                while data.get('status') in ('pending', 'running'):
                    job_id = data.get('id')
                    if not isinstance(job_id, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', job_id):
                        raise ValueError('Invalid lookup job')
                    with self._cache_lock:
                        # Keep the same job across caller timeouts for ten minutes.
                        # Never extend the lifetime merely because a retry polled it.
                        if lookup_key not in self._pending_jobs:
                            self._pending_jobs[lookup_key] = (time.monotonic() + 600, job_id)
                        while len(self._pending_jobs) > MAX_CACHE_ENTRIES:
                            self._pending_jobs.popitem(last=False)
                    if data['status'] != previous_status:
                        log.info('Brand Lookup job %s: %s', job_id, data['status'])
                        previous_status = data['status']
                    if polls:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise requests.Timeout()
                        time.sleep(min(1.5, remaining))
                    data = self._request(session, 'GET', self.endpoint.rstrip('/') + '/' + quote(job_id, safe=''),
                                         deadline, retries)
                    polls += 1
                if data.get('status') in ('error', 'cancelled'):
                    with self._cache_lock:
                        self._pending_jobs.pop(lookup_key, None)
                    raise ValueError('Lookup job failed')
                if 'result' in data:
                    data = data['result']
                if not isinstance(data, dict):
                    raise ValueError('Invalid lookup result')
                result = normalize_brand(data, hostname)
                result['bkb'] = self._bkb_check(data, result, lookup_key)
                with self._cache_lock:
                    self._pending_jobs.pop(lookup_key, None)
                log.info('Brand Lookup completed: %s', result['status'])
            finally:
                if self._session is None:
                    session.close()
            if self.config.brand_lookup_cache_ttl_seconds and time.monotonic() < deadline:
                with self._cache_lock:
                    self._cache[lookup_key] = (time.monotonic() + self.config.brand_lookup_cache_ttl_seconds, result)
                    while len(self._cache) > MAX_CACHE_ENTRIES:
                        self._cache.popitem(last=False)
            return copy.deepcopy(result)
        except Exception as exc:
            # Exception text can contain the input URL, credentials or upstream configuration.
            log.warning('Brand Lookup unavailable (%s)', type(exc).__name__)
            return {'status': 'UNAVAILABLE'}

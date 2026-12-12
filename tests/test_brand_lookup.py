import json
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from app.config import Settings
from app.service import UPIGService


def config(**kw):
    return replace(Settings(), brand_lookup_enabled=True,
                   brand_lookup_base_url='https://lookup.test',
                   brand_lookup_api_path='/configured/jobs', **kw)


def response(data, status=200):
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(data).encode()
    r._content_consumed = True
    return r


def client(data=None, **kw):
    from app.brand_lookup import BrandLookupClient
    session = Mock()
    session.request.return_value = response({} if data is None else data)
    return BrandLookupClient(config(**kw), session=session), session


def test_env_controls_endpoint_and_host(monkeypatch):
    from app.brand_lookup import BrandLookupClient
    monkeypatch.setenv('BRAND_LOOKUP_ENABLED', 'true')
    monkeypatch.setenv('BRAND_LOOKUP_API_PATH', '/runtime/jobs')
    for base in ('https://first.test', 'https://second.test:9443'):
        monkeypatch.setenv('BRAND_LOOKUP_BASE_URL', base)
        session = Mock()
        session.request.return_value = response({})
        BrandLookupClient(Settings.from_env(), session=session).lookup('https://example.org')
        assert session.request.call_args.args[:2] == ('POST', base + '/runtime/jobs')


def test_pending_job_is_polled_and_url_is_private():
    c, session = client()
    session.request.side_effect = [response({'id': 'abc123', 'status': 'pending'}),
                                   response({'status': 'done', 'result': {'brand_name': 'Example'}})]
    result = c.lookup('https://user:password@example.org/private?token=SECRET#fragment')
    assert result['status'] == 'BRAND_IDENTIFIED'
    assert session.request.call_args_list[0].kwargs['json'] == {'url': 'https://example.org/private'}
    assert session.request.call_args_list[1].args[:2] == ('GET', 'https://lookup.test/configured/jobs/abc123')
    assert all(not call.kwargs['allow_redirects'] for call in session.request.call_args_list)


@pytest.mark.parametrize('data,url,status', [
    ({}, 'https://unknown.test', 'UNKNOWN'),
    ({'brand_name': 'Shopee', 'official_domains': ['shopee.vn']}, 'https://shopee.vn', 'OFFICIAL_DOMAIN'),
    ({'brand_name': 'Shopee', 'official_domains': ['shopee.vn'], 'is_official_site': True,
      'domain_in_official_list': True}, 'https://shopee.vn.evil.com', 'BRAND_IDENTIFIED'),
    ({'brand_name': 'Shopee', 'official_domains': ['shopee.vn']}, 'https://login.shopee.vn', 'OFFICIAL_DOMAIN'),
    ({'brand_name': 'Shopee', 'official_domains': ['shopee.vn'], 'claimed_brand': 'Shopee'},
     'https://shopee-verify.blogspot.com', 'SUSPECTED_IMPERSONATION'),
    ({'brand_name': 'Shopee', 'official_domains': ['blogspot.com']},
     'https://shopee-verify.blogspot.com', 'BRAND_IDENTIFIED'),
    ({'brand_name': None, 'aliases': 1, 'logos': [None], 'sources': {}, 'official_domains': None},
     'https://example.org', 'UNKNOWN'),
])
def test_normalization(data, url, status):
    c, _ = client(data)
    result = c.lookup(url)
    assert result['status'] == status
    assert result['registered_domain'] != 'shopee.vn' or 'evil.com' not in url


def test_cache_expires_and_does_not_leak_mutations(monkeypatch):
    c, session = client({'brand_name': 'Example'}, brand_lookup_cache_ttl_seconds=10)
    now = [100.0]
    monkeypatch.setattr('app.brand_lookup.time.monotonic', lambda: now[0])
    c.lookup('https://example.org/a?token=one')['brand_name'] = 'changed'
    assert c.lookup('https://example.org/a?token=two')['brand_name'] == 'Example'
    assert session.request.call_count == 1
    now[0] = 111.0
    c.lookup('https://example.org/a')
    assert session.request.call_count == 2


def test_timeout_retries_once_and_does_not_expose_error(caplog):
    c, session = client()
    session.request.side_effect = requests.Timeout('https://secret.test/?token=SECRET')
    assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'
    assert session.request.call_count == 2
    assert 'SECRET' not in caplog.text


@pytest.mark.parametrize('status,calls', [(401, 1), (404, 1), (503, 2)])
def test_http_retry_policy(status, calls):
    c, session = client()
    session.request.return_value = response({}, status)
    assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'
    assert session.request.call_count == calls


def test_invalid_and_oversized_json():
    for data in ([], {'description': 'x' * 2100000}):
        c, _ = client(data)
        assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'


def test_untrusted_links_and_base64_are_filtered():
    c, _ = client({'brand_name': 'Example', 'sources': ['javascript:alert(1)', 'https://example.org/?token=secret'],
                   'logos': [{'url': 'file:///secret'}, {'data_uri': 'data:image/svg+xml;base64,AAAA'},
                             {'data_uri': 'data:image/png;base64,' + 'A' * 400000}]})
    result = c.lookup('https://example.org')
    assert result['logos'] == []
    assert result['sources'] == ['https://example.org/']


def test_page_brand_claim_requires_actual_brand_identity():
    c, _ = client({'brand_name': 'Shopee', 'official_domains': ['shopee.vn'],
                   'page': {'fetched': True, 'site_name': 'Shopee'}})
    assert c.lookup('https://verify-shop.example.org')['status'] == 'SUSPECTED_IMPERSONATION'
    c, _ = client({'brand_name': 'Shopee', 'official_domains': ['shopee.vn'],
                   'page': {'fetched': True, 'title': 'NotShopeeSimilar'}})
    assert c.lookup('https://verify-shop.example.org')['status'] == 'BRAND_IDENTIFIED'
    c, _ = client({'brand_name': 'Shopee', 'official_domains': ['shopee.vn'],
                   'page': {'fetched': True, 'title': 'How to report Shopee phishing scams'}})
    assert c.lookup('https://consumer-advice.example.org')['status'] == 'BRAND_IDENTIFIED'


@pytest.mark.parametrize('reasoning,expected', [
    ('Trang whatsapp-verify.blogspot.com tự nhận diện bằng thương hiệu WhatsApp nhưng sử dụng tên miền blogspot.com, '
     'không thuộc hệ thống tên miền chính thức của WhatsApp. PhishDestroy ghi nhận website này giả mạo WhatsApp, '
     'có dấu hiệu phishing và được đánh giá độc hại; WhatsApp chính thức thuộc Meta và sử dụng whatsapp.com.',
     'SUSPECTED_IMPERSONATION'),
    ('Trang whatsapp-verify.blogspot.com không tự nhận diện bằng thương hiệu WhatsApp. '
     'Không có căn cứ kết luận trang này giả mạo WhatsApp.', 'BRAND_IDENTIFIED'),
    ('Trang whatsapp-verify.blogspot.com đăng bài hướng dẫn nhận biết các website giả mạo WhatsApp.',
     'BRAND_IDENTIFIED'),
])
def test_upstream_reasoning_is_evidence_and_is_preserved(reasoning, expected):
    c, _ = client({'brand_name': 'WhatsApp', 'organization': 'Meta Platforms, Inc.',
                   'official_domains': ['whatsapp.com', 'whatsapp.net'],
                   'is_official_site': False, 'confidence': 'HIGH', 'reasoning': reasoning,
                   'sources': ['https://phishdestroy.io/domain/whatsapp-verify.blogspot.com/']})
    result = c.lookup('https://whatsapp-verify.blogspot.com/')
    assert result['status'] == expected
    assert result['is_official_site'] is False
    assert result['reasoning'] == reasoning


def test_pending_job_uses_single_timeout_budget(monkeypatch):
    c, session = client(brand_lookup_timeout_seconds=15)
    clock = [0.0]
    monkeypatch.setattr('app.brand_lookup.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('app.brand_lookup.time.sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    def request(*a, **kw):
        clock[0] += 4
        return response({'id': 'abc', 'status': 'pending'})
    session.request.side_effect = request
    assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'
    assert session.request.call_count <= 4
    assert all(0 < call.kwargs['timeout'] <= 15 for call in session.request.call_args_list)


def test_chatgpt_job_can_take_longer_than_one_http_timeout(monkeypatch):
    from app.brand_lookup import BrandLookupClient
    monkeypatch.setenv('BRAND_LOOKUP_TIMEOUT_SECONDS', '180')
    monkeypatch.setenv('BRAND_LOOKUP_HTTP_TIMEOUT_SECONDS', '5')
    cfg = replace(Settings.from_env(), brand_lookup_enabled=True,
                  brand_lookup_base_url='https://lookup.test', brand_lookup_api_path='/configured/jobs')
    clock = [0.0]
    monkeypatch.setattr('app.brand_lookup.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('app.brand_lookup.time.sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    session = Mock()
    polls = [0]
    def request(method, url, **kwargs):
        assert kwargs['timeout'] <= 5
        if method == 'POST':
            return response({'id': 'slowworker', 'status': 'pending'})
        clock[0] += 4
        polls[0] += 1
        return response({'id': 'slowworker', 'status': 'running'} if polls[0] < 8 else
                        {'id': 'slowworker', 'status': 'done', 'result': {'brand_name': 'WhatsApp'}})
    session.request.side_effect = request
    result = BrandLookupClient(cfg, session=session).lookup('https://whatsapp-verify.blogspot.com')
    assert clock[0] > 15
    assert result['brand_name'] == 'WhatsApp'
    assert [call.args[0] for call in session.request.call_args_list].count('POST') == 1


def test_next_lookup_resumes_a_timed_out_upstream_job(monkeypatch):
    c, session = client(brand_lookup_timeout_seconds=15)
    clock = [0.0]
    monkeypatch.setattr('app.brand_lookup.time.monotonic', lambda: clock[0])
    monkeypatch.setattr('app.brand_lookup.time.sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    finish = [False]
    def request(method, url, **kwargs):
        clock[0] += 4
        if finish[0]:
            return response({'id': 'existing', 'status': 'done', 'result': {'brand_name': 'WhatsApp'}})
        return response({'id': 'existing', 'status': 'pending'})
    session.request.side_effect = request
    assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'
    finish[0] = True
    assert c.lookup('https://example.org')['brand_name'] == 'WhatsApp'
    assert [call.args[0] for call in session.request.call_args_list].count('POST') == 1
    assert session.request.call_args.args[0] == 'GET'


def test_missing_configuration_and_disabled_lookup_do_not_request(caplog):
    from app.brand_lookup import BrandLookupClient
    for cfg in (replace(config(), brand_lookup_enabled=False),
                replace(config(), brand_lookup_base_url=''),
                replace(config(), brand_lookup_api_path='')):
        session = Mock()
        BrandLookupClient(cfg, session=session).lookup('https://example.org')
        session.request.assert_not_called()
    assert 'check BRAND_LOOKUP_BASE_URL' in caplog.text


@pytest.mark.parametrize('label,enabled,missing,expected', [
    ('BENIGN', True, False, 'UNAVAILABLE'), ('PHISHING', False, False, None),
    ('PHISHING', True, True, None), ('PHISHING', True, False, 'UNAVAILABLE'),
])
def test_prediction_survives_lookup(label, enabled, missing, expected):
    cfg = replace(config(), brand_lookup_enabled=enabled,
                  brand_lookup_base_url='' if missing else 'https://lookup.test')
    svc = UPIGService(cfg)
    raw = {'prediction': label, 'phishing_probability': .8, 'threshold': .45, 'mode': 'url'}
    svc.model = Mock()
    svc.model.predict.return_value = raw
    svc.brand_lookup = Mock()
    def lookup(url):
        assert not svc._lock.locked()
        raise requests.Timeout('private')
    svc.brand_lookup.lookup.side_effect = lookup
    result = svc.predict_url_only('https://example.org')
    for key, value in raw.items():
        assert result[key] == value
    assert (result['brand_analysis'] or {}).get('status') == expected
    assert svc.brand_lookup.lookup.call_count == (1 if expected else 0)


@pytest.mark.parametrize('failure', [False, True])
@pytest.mark.parametrize('label', ['BENIGN', 'PHISHING'])
def test_actual_scan_polling_preserves_brand_analysis(tmp_path, monkeypatch, failure, label):
    from app.main import create_app
    app = create_app(replace(config(), models_dir=tmp_path))
    monkeypatch.setattr('app.main.validate_public_url', lambda url: url)
    monkeypatch.setattr('app.safe_crawler.capture_public', lambda *a, **k: {})
    with TestClient(app) as api:
        svc = app.state.service
        svc.model = Mock()
        svc.model.predict.return_value = {'prediction': label, 'phishing_probability': .8,
                                         'threshold': .5, 'mode': 'url'}
        svc.brand_lookup = Mock()
        svc.brand_lookup.lookup.return_value = {'status': 'BRAND_IDENTIFIED', 'brand_name': 'Example'}
        if failure:
            svc.brand_lookup.lookup.side_effect = requests.Timeout()
        job = api.post('/api/v1/scans', json={'url': 'https://example.org'}).json()
        for _ in range(100):
            job = api.get('/api/v1/scans/' + job['scan_id']).json()
            if job['status'] == 'completed':
                break
            time.sleep(.01)
        assert job['status'] == 'completed'
        assert job['result']['prediction'] == label
        assert job['result']['brand_analysis']['status'] == ('UNAVAILABLE' if failure else 'BRAND_IDENTIFIED')


def test_lookup_keeps_page_path_and_caches_distinct_pages_separately():
    c, session = client({'brand_name': 'CAR'})
    c.lookup('https://www.gov.br/car/pt-br?token=secret#section')
    assert session.request.call_args.kwargs['json'] == {'url': 'https://www.gov.br/car/pt-br'}
    session.request.return_value = response({'brand_name': 'Agricultura'})
    assert c.lookup('https://www.gov.br/agricultura/pt-br')['brand_name'] == 'Agricultura'
    assert c.lookup('https://www.gov.br/car/pt-br')['brand_name'] == 'CAR'
    assert session.request.call_count == 2


def test_upstream_official_opinion_is_separate_from_domain_match():
    c, _ = client({'brand_name': 'Cadastro Ambiental Rural (CAR)',
                   'official_domains': ['.gov.br', 'car.gov.br'],
                   'is_official_site': True, 'domain_in_official_list': False,
                   'page': {'fetched': True, 'site_name': 'Cadastro Ambiental Rural (CAR)'}})
    result = c.lookup('https://www.gov.br/car/pt-br')
    assert result['is_official_site'] is True
    assert result['domain_in_official_list'] is False
    assert result['status'] == 'BRAND_IDENTIFIED'
    assert result['official_domains'] == ['.gov.br', 'car.gov.br']


def test_blocked_transport_cannot_exceed_budget_or_create_unbounded_workers():
    import threading
    from app.brand_lookup import BrandLookupClient
    release = threading.Event()
    session = Mock()
    def blocked(*a, **kw):
        release.wait(1)
        return response({})
    session.request.side_effect = blocked
    c = BrandLookupClient(config(brand_lookup_timeout_seconds=.05), session=session)
    started = time.monotonic()
    try:
        for _ in range(3):
            assert c.lookup('https://example.org')['status'] == 'UNAVAILABLE'
        assert time.monotonic() - started < .5
        assert session.request.call_count == 2
    finally:
        release.set()

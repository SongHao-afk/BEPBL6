import socket

import pytest

from app.url_safety import UnsafeURL, normalize_http_url, validate_public_url


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "javascript:alert(1)",
    "http://a.com:8080", "https://u:p@public.org/path",
    "https://public.org\\@127.0.0.1", "https://x.org/\nquery",
])
def test_bad_syntax(url):
    with pytest.raises(UnsafeURL):
        normalize_http_url(url)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1", "http://10.0.0.1", "http://169.254.169.254",
    "http://[::1]", "http://[::ffff:127.0.0.1]", "https://foo.local",
    "http://localhost", "http://192.168.0.50", "http://0.0.0.0",
])
def test_local_targets_blocked(url):
    with pytest.raises(UnsafeURL):
        validate_public_url(url)


def test_dns_resolution_blocks_private_even_if_one_public(monkeypatch):
    def fake_dns(*args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443)),
        ]
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    with pytest.raises(UnsafeURL):
        validate_public_url("https://good.test-site.org/")


def test_valid_public_domain_with_dns_stub(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))])
    assert validate_public_url("www.public-site.org") == "https://www.public-site.org"


def test_url_only_does_not_need_dns():
    assert normalize_http_url("127.0.0.1/test") == "https://127.0.0.1/test"

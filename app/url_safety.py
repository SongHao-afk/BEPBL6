"""Input validation and basic outbound SSRF protections.

IMPORTANT: Application-level DNS checks cannot prevent DNS rebinding completely.
Use an OS/container egress firewall that blocks loopback, link-local and private
ranges for any publicly reachable URL-scanning service.
"""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit


class UnsafeURL(ValueError):
    """Rejected URL, unsupported scheme, or non-public network target."""


_DENIED_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".test", ".invalid")


def normalize_http_url(value: str) -> str:
    if not isinstance(value, str):
        raise UnsafeURL("URL must be text")
    url = value.strip()
    if not url or len(url) > 2048:
        raise UnsafeURL("URL must contain 1 to 2048 characters")
    if any(ord(c) < 32 or ord(c) == 127 or c == "\\" for c in url):
        raise UnsafeURL("URL contains control characters or backslashes")
    if "://" not in url:
        url = "https://" + url
    try:
        p = urlsplit(url)
        host = p.hostname
        port = p.port
    except ValueError as exc:
        raise UnsafeURL("Malformed URL") from exc
    if p.scheme.lower() not in ("http", "https") or not host:
        raise UnsafeURL("Only http:// or https:// URLs with a hostname are allowed")
    if "@" in p.netloc or p.username is not None or p.password is not None:
        raise UnsafeURL("URLs containing credentials are not allowed")
    if len(host) > 253 or any(c.isspace() for c in host):
        raise UnsafeURL("Invalid hostname")
    # Do not allow access to custom administrative ports.
    expected = 443 if p.scheme.lower() == "https" else 80
    if port is not None and port != expected:
        raise UnsafeURL("Only the standard HTTP/HTTPS ports are allowed")
    return url


def validate_public_url(value: str) -> str:
    url = normalize_http_url(value)
    p = urlsplit(url)
    host = (p.hostname or "").lower().rstrip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(_DENIED_SUFFIXES):
        raise UnsafeURL("Local and internal hostnames cannot be crawled")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not literal.is_global:
            raise UnsafeURL("Private, loopback, reserved or link-local IP addresses are blocked")
        return url
    try:
        # All returned addresses must be public (not merely the first one).
        records = socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80),
                                     type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OverflowError, OSError) as exc:
        raise UnsafeURL("Hostname could not be resolved to a public IP address") from exc
    if not records:
        raise UnsafeURL("Hostname has no usable public IP address")
    for record in records:
        try:
            address = ipaddress.ip_address(record[4][0].split("%", 1)[0])
        except ValueError as exc:
            raise UnsafeURL("DNS returned an invalid address") from exc
        if not address.is_global:
            raise UnsafeURL("DNS returned a private, loopback or non-public IP address")
    return url

import asyncio
import socket
import threading

import pytest

from taskpaw.web.security import NetworkPolicyError, normalize_url, resolve_public


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://",
        "http://user@example.com",
        "https://example.com:80/",
        "http://example.com:",
        "http://example.com:99999",
        "http://127.1",
        "http://0x7f000001",
        "http://0177.0.0.1",
        "http://2130706433",
        "http://exa%6dple.com",
        "http://a.com\\@b.com",
        "http://a.com/%xx",
        "http://a.com/%0d",
        "http://a.com/\t",
        "http://[fe80::1%25eth0]",
    ],
)
def test_invalid_url(url):
    with pytest.raises(NetworkPolicyError, match="Invalid"):
        normalize_url(url)


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "x.localhost",
        "127.0.0.1",
        "10.0.0.1",
        "100.64.0.1",
        "169.254.169.254",
        "168.63.129.16",
        "224.0.0.1",
        "240.0.0.1",
        "0.0.0.0",
        "[::1]",
        "[ff02::1]",
        "[::ffff:8.8.8.8]",
        "[64:ff9b::a00:1]",
        "[2002:a00:1::1]",
    ],
)
def test_nonpublic_literal(host):
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(resolve_public(normalize_url(f"http://{host}"), 1))
    assert error.value.code == "SSRF_BLOCKED"


def test_normalization_preserves_query():
    assert str(normalize_url("HTTPS://ExAmPlE.com:443/a?k=1&k=2#f")) == (
        "https://example.com/a?k=1&k=2"
    )


@pytest.mark.parametrize(
    "answers,code",
    [
        ([(socket.AF_INET, "8.8.8.8"), (socket.AF_INET, "127.0.0.1")], "SSRF_BLOCKED"),
        ([(socket.AF_INET, "invalid")], "DNS_ERROR"),
        ([], "DNS_ERROR"),
        (None, "DNS_ERROR"),
    ],
)
def test_dns_fails_closed(monkeypatch, answers, code):
    async def run():
        def resolve(*args, **kwargs):
            if answers is None:
                raise socket.gaierror()
            return [(family, 0, 0, "", (address, 80)) for family, address in answers]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        with pytest.raises(NetworkPolicyError) as error:
            await resolve_public(normalize_url("https://example.com"), 1)
        assert error.value.code == code

    asyncio.run(run())


def test_dns_deadline_returns_without_waiting_for_os_resolver(monkeypatch):
    release = threading.Event()
    finished = threading.Event()

    def resolve(*args, **kwargs):
        release.wait(timeout=2)
        finished.set()
        return []

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    try:
        with pytest.raises(NetworkPolicyError) as error:
            asyncio.run(resolve_public(normalize_url("https://example.com"), 0.05))
        assert error.value.code == "TIMEOUT" and not finished.is_set()
    finally:
        release.set()

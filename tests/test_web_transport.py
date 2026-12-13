import asyncio
import socket
import ssl

import httpcore
import pytest

from taskpaw.web.security import NetworkPolicyError
from taskpaw.web.state import WebTask
from taskpaw.web.transport import WebLimits, request_web


class Wire(httpcore.AsyncNetworkStream):
    def __init__(self, frames):
        self.frames = iter(frames)
        self.closed = False
        self.request = bytearray()
        self.tls = None
        self.reads = 0

    async def read(self, max_bytes, timeout=None):
        self.reads += 1
        frame = next(self.frames, b"")
        if frame is None:
            await asyncio.Event().wait()
        return frame

    async def write(self, buffer, timeout=None):
        self.request.extend(buffer)

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.tls = (ssl_context, server_hostname)
        return self

    async def aclose(self):
        self.closed = True

    def get_extra_info(self, info):
        return None


def install_wire(monkeypatch, *wires):
    connected = []
    iterator = iter(wires)

    async def connect(self, host, port, **kwargs):
        connected.append((host, port))
        return next(iterator)

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
    return connected


def test_connection_ip_host_tls_and_environment(monkeypatch):
    wire = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nOK"])
    connected = install_wire(monkeypatch, wire)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8080")

    async def run():
        dns = []

        def resolve(host, *args, **kwargs):
            dns.append(host)
            address = "8.8.8.8" if len(dns) == 1 else "127.0.0.1"
            return [(socket.AF_INET, 0, 0, "", (address, 443))]

        monkeypatch.setattr(socket, "getaddrinfo", resolve)
        assert (await request_web("https://example.com/path?a=1")).text == "OK"
        assert dns == ["example.com."]

    asyncio.run(run())
    assert connected == [("8.8.8.8", 443)]
    assert b"Host: example.com\r\n" in wire.request
    assert b"GET /path?a=1 HTTP/1.1" in wire.request
    context, hostname = wire.tls
    assert hostname == "example.com" and context.check_hostname
    assert context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize(
    "target,code",
    [
        ("https://127.0.0.1/", "SSRF_BLOCKED"),
        ("http://8.8.8.8/", "REDIRECT_BLOCKED"),
    ],
)
def test_redirect_rechecked(monkeypatch, target, code):
    wire = Wire([f"HTTP/1.1 302 Found\r\nLocation: {target}\r\n\r\n".encode()])
    connected = install_wire(monkeypatch, wire)
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("https://8.8.8.8", authorize_redirect=lambda _: True))
    assert error.value.code == code
    assert connected == [("8.8.8.8", 443)]
    assert wire.closed


@pytest.mark.parametrize(
    "headers,body,limits,code",
    [
        (b"Content-Length: 999\r\n", [], WebLimits(max_response_bytes=8), "RESPONSE_TOO_LARGE"),
        (b"", [b"123456789"], WebLimits(max_response_bytes=8), "RESPONSE_TOO_LARGE"),
        (b"", [b"123456789"], WebLimits(max_decoded_bytes=8), "DECODE_LIMIT_EXCEEDED"),
        (b"Content-Encoding: gzip\r\n", [], WebLimits(), "UNSUPPORTED_ENCODING"),
        (b"Content-Disposition: attachment\r\n", [], WebLimits(), "UNSUPPORTED_CONTENT_TYPE"),
        (b"", [None], WebLimits(request_deadline=0.1), "TIMEOUT"),
    ],
)
def test_bounded_response_closes_connection(monkeypatch, headers, body, limits, code):
    wire = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n" + headers + b"\r\n", *body])
    install_wire(monkeypatch, wire)
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("https://8.8.8.8", limits=limits))
    assert error.value.code == code
    assert wire.closed


def test_cancelled_stream_closes(monkeypatch):
    wire = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n", None])
    install_wire(monkeypatch, wire)

    async def run():
        task = asyncio.create_task(request_web("http://8.8.8.8"))
        async with asyncio.timeout(2):
            while wire.reads < 2:
                await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert wire.closed


def test_transient_response_retries_but_http_404_does_not(monkeypatch):
    first = Wire([b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\n\r\n"])
    second = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nOK"])
    connected = install_wire(monkeypatch, first, second)
    assert asyncio.run(request_web("https://8.8.8.8/")).text == "OK"
    assert len(connected) == 2 and first.closed and second.closed

    missing = Wire([b"HTTP/1.1 404 Not Found\r\n\r\n"])
    connected = install_wire(monkeypatch, missing)
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("https://8.8.8.8/"))
    assert error.value.code == "HTTP_ERROR" and len(connected) == 1


def test_binary_response_disguised_as_text_is_rejected(monkeypatch):
    wire = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nA\x00B"])
    install_wire(monkeypatch, wire)
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("http://8.8.8.8"))
    assert error.value.code == "UNSUPPORTED_CONTENT_TYPE" and wire.closed


def test_tls_verification_failure_does_not_retry(monkeypatch):
    class InvalidCertificate(Wire):
        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            assert ssl_context.check_hostname and ssl_context.verify_mode == ssl.CERT_REQUIRED
            try:
                raise ssl.SSLCertVerificationError("test certificate mismatch")
            except ssl.SSLCertVerificationError as exc:
                raise httpcore.ConnectError("TLS failed") from exc

    connected = install_wire(monkeypatch, InvalidCertificate([]))
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("https://8.8.8.8/"))
    assert error.value.code == "TLS_ERROR" and len(connected) == 1


def test_redirect_and_retry_share_the_task_attempt_budget(monkeypatch):
    redirect = Wire([b"HTTP/1.1 302 Found\r\nLocation: /next\r\nSet-Cookie: sid=never\r\n\r\n"])
    retry = Wire([b"HTTP/1.1 503 Unavailable\r\nRetry-After: 0\r\n\r\n"])
    connected = install_wire(monkeypatch, redirect, retry)
    limits = WebLimits(max_http_attempts=2)
    task = WebTask(limits)
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(request_web("https://8.8.8.8/", limits=limits, task=task))
    assert error.value.code == "BUDGET_EXCEEDED"
    assert task.attempts == len(connected) == 2
    assert b"GET /next HTTP/1.1" in retry.request and b"Cookie:" not in retry.request


def test_byte_budget_is_shared_and_counts_the_rejected_chunk(monkeypatch):
    first = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n123456"])
    second = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n7890"])
    install_wire(monkeypatch, first, second)
    limits = WebLimits(max_task_response_bytes=8)
    task = WebTask(limits)

    async def run():
        return await asyncio.gather(
            request_web("http://8.8.8.8/a", limits=limits, task=task),
            request_web("http://8.8.8.8/b", limits=limits, task=task),
            return_exceptions=True,
        )

    results = asyncio.run(run())
    errors = [result.code for result in results if isinstance(result, NetworkPolicyError)]
    assert errors == ["BUDGET_EXCEEDED"]
    assert task.attempts == 2 and task.bytes_received == 10


def test_transport_log_excludes_user_url_query_and_body(monkeypatch, caplog):
    wire = Wire([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nPRIVATE_BODY"])
    install_wire(monkeypatch, wire)
    caplog.set_level("INFO")
    asyncio.run(request_web("https://8.8.8.8/?key=PRIVATE_QUERY"))
    assert "tool=web_fetch provider=local outcome=OK" in caplog.text
    assert "task_attempts=1 task_bytes=12" in caplog.text
    assert "PRIVATE_QUERY" not in caplog.text and "PRIVATE_BODY" not in caplog.text

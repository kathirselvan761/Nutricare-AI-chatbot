"""Automated tests for NutriCare AI secure HTTPS downloader and DNS pinning."""

from __future__ import annotations

import hashlib
import socket
import ssl
from pathlib import Path

import httpcore
import httpx
import pytest

from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.secure_downloader import (
    PinnedHTTPSTransport,
    PinnedPublicNetworkBackend,
    SSRFSecurityError,
    SecureDownloader,
    validate_public_ip,
)


def _cfg(tmp_path: Path, **overrides) -> CollectionConfig:
    kb = tmp_path / "medical"
    raw = kb / "raw"
    meta = kb / "metadata"
    tmp_dl = raw / ".tmp"
    src = kb / "sources"
    raw.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    defaults = {
        "base_dir": tmp_path,
        "medical_kb_dir": kb,
        "raw_dir": raw,
        "metadata_dir": meta,
        "temp_dir": tmp_dl,
        "source_registry_dir": src,
        "org_evidence_path": src / "organization_verification_evidence.json",
        "discovery_manifest_path": src / "document_discovery_manifest.json",
        "collection_manifest_path": src / "collection_manifest.json",
        "clinical_review_queue_path": src / "clinical_review_queue.json",
        "blocked_sources_path": src / "blocked_sources.json",
        "min_request_delay_seconds": 0.0,
    }
    defaults.update(overrides)
    return CollectionConfig(**defaults)


def _downloader_with_handler(cfg: CollectionConfig, handler) -> SecureDownloader:
    def _factory(allowed_domains, on_ip):
        on_ip("93.184.216.34")
        return httpx.MockTransport(handler)

    return SecureDownloader(
        cfg,
        transport_factory=_factory,
        sleep_fn=lambda _: None,
    )


def test_valid_https_download_and_duplicate_skip(tmp_path):
    cfg = _cfg(tmp_path)
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()

    def handler(request):
        assert "cookie" not in request.headers
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=pdf_bytes,
        )

    dl = _downloader_with_handler(cfg, handler)
    res1 = dl.download_document(
        source_id="who_guide_01",
        source_url="https://www.who.int/docs/guide.pdf",
        document_format="pdf",
        allowed_domains=("who.int", "www.who.int"),
    )
    assert res1.status == "DOWNLOADED"
    assert res1.file_sha256 == expected_sha
    assert res1.resolved_ip == "93.184.216.34"
    assert (cfg.raw_dir / "who_guide_01.pdf").read_bytes() == pdf_bytes

    # Duplicate download does not overwrite existing file
    res2 = dl.download_document(
        source_id="who_guide_01",
        source_url="https://www.who.int/docs/guide.pdf",
        document_format="pdf",
        allowed_domains=("who.int", "www.who.int"),
    )
    assert res2.status == "SKIPPED_EXISTS"
    assert res2.file_sha256 == expected_sha


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://www.who.int/docs/guide.pdf",
        "https://attacker.example/guide.pdf",
        "https://who.int.attacker.example/guide.pdf",
        "https://127.0.0.1/guide.pdf",
        "https://[::1]/guide.pdf",
        "https://localhost/guide.pdf",
        "https://user:pass@www.who.int/guide.pdf",
        "https://www.who.int:8443/guide.pdf",
    ],
)
def test_unsafe_urls_blocked_before_network(tmp_path, bad_url):
    cfg = _cfg(tmp_path)
    called = False

    def handler(request):
        nonlocal called
        called = True
        return httpx.Response(200)

    dl = _downloader_with_handler(cfg, handler)
    res = dl.download_document(
        source_id="who_bad_url",
        source_url=bad_url,
        document_format="pdf",
        allowed_domains=("who.int", "www.who.int"),
    )
    assert res.status == "BLOCKED"
    assert called is False


@pytest.mark.parametrize(
    "unsafe_ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
    ],
)
def test_private_ipv4_and_ipv6_addresses_rejected(unsafe_ip):
    with pytest.raises(SSRFSecurityError):
        validate_public_ip(unsafe_ip)


def test_dns_rebinding_and_pinned_connect_protection(monkeypatch):
    backend = PinnedPublicNetworkBackend(allowed_domains=("www.who.int",))

    # Case 1: Mixed/rebinding DNS answer containing a private IP aborts BEFORE connect.
    connect_calls = []
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
        ],
    )
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda addr, timeout=None, source_address=None: connect_calls.append(addr),
    )
    with pytest.raises(httpcore.ConnectError, match="non-public"):
        backend.connect_tcp("www.who.int", 443)
    assert connect_calls == []

    # Case 2: Valid public DNS answer pins create_connection directly to IP string (no re-resolve).
    class DummySock:
        def __init__(self, peer_ip: str):
            self._peer_ip = peer_ip

        def getpeername(self):
            return (self._peer_ip, 443)

        def setsockopt(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        ],
    )
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda addr, timeout=None, source_address=None: (
            connect_calls.append(addr) or DummySock(addr[0])
        ),
    )
    stream = backend.connect_tcp("www.who.int", 443)
    assert connect_calls == [("93.184.216.34", 443)]
    stream.close()

    # Case 3: Connected peer IP mismatch is rejected.
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda addr, timeout=None, source_address=None: DummySock("10.0.0.5"),
    )
    with pytest.raises(httpcore.ConnectError):
        backend.connect_tcp("www.who.int", 443)


def test_redirect_validation_and_redirect_limit(tmp_path):
    cfg = _cfg(tmp_path, max_redirects=2)
    pdf_bytes = b"%PDF-1.4\n%%EOF\n"

    # Valid same-domain HTTPS redirect succeeds
    def valid_redirect_handler(request):
        if request.url.path == "/start.pdf":
            return httpx.Response(302, headers={"Location": "/final.pdf"})
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=pdf_bytes,
        )

    dl = _downloader_with_handler(cfg, valid_redirect_handler)
    ok_res = dl.download_document(
        source_id="who_redir_ok",
        source_url="https://www.who.int/start.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert ok_res.status == "DOWNLOADED"
    assert ok_res.redirect_count == 1
    assert ok_res.final_url == "https://www.who.int/final.pdf"

    # Redirect to unapproved external host is blocked
    def evil_redirect_handler(request):
        return httpx.Response(
            302,
            headers={"Location": "https://evil.example/payload.pdf"},
        )

    dl_evil = _downloader_with_handler(cfg, evil_redirect_handler)
    bad_res = dl_evil.download_document(
        source_id="who_redir_bad",
        source_url="https://www.who.int/start.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert bad_res.status == "BLOCKED"
    assert "redirect" in (bad_res.error_reason or "").lower()

    # Exceeding max_redirects is blocked
    def loop_redirect_handler(request):
        return httpx.Response(302, headers={"Location": "/hop.pdf"})

    dl_loop = _downloader_with_handler(cfg, loop_redirect_handler)
    loop_res = dl_loop.download_document(
        source_id="who_redir_loop",
        source_url="https://www.who.int/hop.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert loop_res.status == "BLOCKED"
    assert "redirect limit" in (loop_res.error_reason or "").lower()


def test_timeout_size_limits_content_type_and_cleanup(tmp_path):
    cfg = _cfg(
        tmp_path,
        max_document_bytes=1024,
        max_decompressed_bytes=1024,
        max_retries=1,
    )

    # Timeout handling
    def timeout_handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    res_to = _downloader_with_handler(cfg, timeout_handler).download_document(
        source_id="who_timeout",
        source_url="https://www.who.int/a.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert res_to.status == "FAILED"

    # Oversized streaming response rejected & temp file cleaned up
    def huge_handler(request):
        payload = b"%PDF-1.4\n" + b"A" * 2048
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=payload,
        )

    res_huge = _downloader_with_handler(cfg, huge_handler).download_document(
        source_id="who_huge",
        source_url="https://www.who.int/huge.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert res_huge.status == "BLOCKED"
    assert not (cfg.raw_dir / "who_huge.pdf").exists()
    assert list(cfg.temp_dir.glob("*.part")) == []

    # Wrong Content-Type rejected
    def wrong_ct_handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"<html><body>Not a PDF</body></html>",
        )

    res_ct = _downloader_with_handler(cfg, wrong_ct_handler).download_document(
        source_id="who_wrong_ct",
        source_url="https://www.who.int/not.pdf",
        document_format="pdf",
        allowed_domains=("www.who.int",),
    )
    assert res_ct.status == "FAILED"
    assert "Content-Type" in (res_ct.error_reason or "")


def test_tls_verification_and_trust_env_preserved():
    transport = PinnedHTTPSTransport(allowed_domains=("www.who.int",))
    try:
        ssl_ctx = transport._pool._ssl_context
        assert ssl_ctx is not None
        assert ssl_ctx.check_hostname is True
        assert ssl_ctx.verify_mode == ssl.CERT_REQUIRED
    finally:
        transport.close()

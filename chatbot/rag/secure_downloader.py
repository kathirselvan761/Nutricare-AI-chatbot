"""
NutriCare AI - Secure Medical Document Downloader.

Implements HTTPS-only downloading with:
- Exact official domain/subdomain allowlisting
- DNS resolution validation with connect-time IP pinning (prevents DNS rebinding)
- Post-connect peer IP verification
- Preserved TLS certificate and hostname verification
- Manual hop-by-hop redirect validation and redirect limit enforcement
- Disabled environment proxy inheritance (trust_env=False)
- Streaming wire and decompressed size limits
- Safe temporary file handling, atomic placement, and SHA256 calculation
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import socket
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import httpcore
import httpx

from chatbot.rag.collection_config import (
    ALLOWED_CONTENT_TYPES,
    USER_AGENT,
    CollectionConfig,
    CollectionConfigError,
    generate_safe_filename,
    resolve_raw_document_path,
)
from chatbot.rag.collection_schemas import SecureDownloadResult
from chatbot.rag.source_validator import (
    SourceValidationError,
    validate_source_url,
)


class SecureDownloadError(RuntimeError):
    """Base error for secure download rejections and failures."""


class SSRFSecurityError(SecureDownloadError):
    """Raised when URL, DNS, IP, redirect, or TLS safety checks fail."""


class DownloadLimitError(SecureDownloadError):
    """Raised when size, count, or redirect limits are exceeded."""


def validate_public_ip(ip_str: str) -> str:
    """
    Validate that an IP address string is a strictly public routable IP.

    Rejects private, loopback, link-local, multicast, reserved, unspecified,
    CGNAT, documentation, and unsafe IPv4-mapped IPv6 addresses.
    """
    try:
        ip = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError as error:
        raise SSRFSecurityError(f"Invalid IP address '{ip_str}': {error}") from None

    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        candidates.append(ip.ipv4_mapped)

    for addr in candidates:
        if (
            not addr.is_global
            or addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            raise SSRFSecurityError(
                f"Blocked non-public destination IP address: {ip_str}"
            )

    return ip.compressed


class PinnedPublicNetworkBackend(httpcore.SyncBackend):
    """
    httpcore network backend that prevents DNS rebinding by resolving DNS once,
    validating every returned address is globally routable, and pinning the TCP
    socket directly to that validated IP address before TLS SNI verification.
    """

    def __init__(
        self,
        allowed_domains: Sequence[str] | frozenset[str],
        *,
        on_connected_ip: Callable[[str], None] | None = None,
    ) -> None:
        self.allowed_domains = frozenset(d.strip().lower() for d in allowed_domains)
        self.on_connected_ip = on_connected_ip

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ) -> httpcore.NetworkStream:
        normalized_host = host.strip().lower()
        if port != 443:
            raise httpcore.ConnectError(f"Blocked non-HTTPS port: {port}")
        if normalized_host not in self.allowed_domains:
            raise httpcore.ConnectError(
                f"Blocked unapproved host at connect time: {normalized_host}"
            )

        try:
            addr_infos = socket.getaddrinfo(
                normalized_host,
                port,
                type=socket.SOCK_STREAM,
            )
        except OSError as error:
            raise httpcore.ConnectError(
                f"DNS resolution failed for {normalized_host}: {error}"
            ) from error

        if not addr_infos:
            raise httpcore.ConnectError(
                f"No DNS addresses resolved for {normalized_host}"
            )

        validated_ips: list[str] = []
        for info in addr_infos:
            raw_ip = info[4][0]
            try:
                validated_ips.append(validate_public_ip(raw_ip))
            except SSRFSecurityError as error:
                raise httpcore.ConnectError(str(error)) from error

        # Deduplicate while preserving DNS order; all addresses are already verified public.
        unique_ips = list(dict.fromkeys(validated_ips))
        source_address = None if local_address is None else (local_address, 0)
        options = list(socket_options) if socket_options else []

        exc_map = {
            socket.timeout: httpcore.ConnectTimeout,
            OSError: httpcore.ConnectError,
            SSRFSecurityError: httpcore.ConnectError,
        }
        with httpcore._exceptions.map_exceptions(exc_map):
            sock = None
            pinned_ip = unique_ips[0]
            last_os_error: OSError | None = None
            for candidate_ip in unique_ips:
                try:
                    sock = socket.create_connection(
                        (candidate_ip, port),
                        timeout,
                        source_address=source_address,
                    )
                    pinned_ip = candidate_ip
                    break
                except OSError as error:
                    last_os_error = error
                    continue
            if sock is None:
                assert last_os_error is not None
                raise last_os_error
            try:
                peer_ip_raw = sock.getpeername()[0]
                peer_ip = validate_public_ip(peer_ip_raw)
                if peer_ip != pinned_ip:
                    raise SSRFSecurityError(
                        f"Connected peer IP '{peer_ip}' did not match pinned IP '{pinned_ip}'."
                    )
                for option in options:
                    sock.setsockopt(*option)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                sock.close()
                raise

        if self.on_connected_ip is not None:
            self.on_connected_ip(pinned_ip)

        return httpcore._backends.sync.SyncStream(sock)


class PinnedHTTPSTransport(httpx.HTTPTransport):
    """HTTPX transport enforcing pinned public IPs, TLS verification, and no env proxies."""

    def __init__(
        self,
        allowed_domains: Sequence[str] | frozenset[str],
        *,
        on_connected_ip: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(verify=True, trust_env=False, retries=0)
        self._pool.close()
        ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
        backend = PinnedPublicNetworkBackend(
            allowed_domains,
            on_connected_ip=on_connected_ip,
        )
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_context,
            http1=True,
            http2=False,
            retries=0,
            network_backend=backend,
        )


def _extract_media_type(content_type_header: str | None) -> str:
    if not content_type_header:
        return ""
    return content_type_header.split(";", 1)[0].strip().lower()


def _quick_first_chunk_check(first_chunk: bytes, document_format: str) -> None:
    """Reject obvious HTML masquerades or executable headers before completing stream."""
    head = first_chunk[:512].lstrip()
    lowered = head.lower()
    if head.startswith((b"MZ", b"\x7fELF", b"PK\x03\x04", b"Rar!", b"7z\xbc\xaf")):
        raise SecureDownloadError("Blocked executable or archive response signature.")

    if document_format == "pdf":
        if lowered.startswith((b"<!doctype html", b"<html", b"<head", b"<script")):
            raise SecureDownloadError(
                "Received HTML response when expecting a PDF document."
            )
        if b"%PDF-" not in first_chunk[:1024]:
            raise SecureDownloadError("Downloaded PDF is missing %PDF- signature.")


class SecureDownloader:
    """Fail-closed HTTPS medical document downloader."""

    def __init__(
        self,
        config: CollectionConfig | None = None,
        *,
        transport_factory: Callable[[tuple[str, ...], Callable[[str], None]], httpx.BaseTransport] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config if config is not None else CollectionConfig()
        self._transport_factory = transport_factory
        self._sleep = sleep_fn
        self._last_request_monotonic: float | None = None

    def _apply_rate_limit(self) -> None:
        delay = self.config.min_request_delay_seconds
        if delay <= 0:
            return
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            if elapsed < delay:
                self._sleep(delay - elapsed)
        self._last_request_monotonic = time.monotonic()

    def _build_transport(
        self,
        allowed_domains: tuple[str, ...],
        ip_holder: list[str],
    ) -> httpx.BaseTransport:
        def _record_ip(ip_addr: str) -> None:
            ip_holder.append(ip_addr)

        if self._transport_factory is not None:
            return self._transport_factory(allowed_domains, _record_ip)
        return PinnedHTTPSTransport(allowed_domains, on_connected_ip=_record_ip)

    def download_document(
        self,
        *,
        source_id: str,
        source_url: str,
        document_format: str,
        allowed_domains: Sequence[str],
        current_download_count: int = 0,
        current_collection_bytes: int = 0,
    ) -> SecureDownloadResult:
        """
        Securely download one permitted official medical document to raw/.

        Never overwrites existing files, never disables TLS or follows
        unvalidated redirects, and cleans up partial temporary files safely.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        allowed_tuple = tuple(dict.fromkeys(d.strip().lower() for d in allowed_domains))

        try:
            validated_url = validate_source_url(
                source_url,
                allowed_domains=allowed_tuple,
                field_name="source_url",
            )
            filename = generate_safe_filename(source_id, document_format)
            target_path = resolve_raw_document_path(
                filename,
                raw_dir=self.config.raw_dir,
            )
        except (SourceValidationError, CollectionConfigError) as error:
            return SecureDownloadResult(
                source_id=source_id,
                source_url=source_url,
                final_url=source_url,
                status="BLOCKED",
                file_size_bytes=0,
                decompressed_size_bytes=0,
                redirect_count=0,
                downloaded_at_utc=now_utc,
                error_reason=str(error),
            )

        self.config.raw_dir.mkdir(parents=True, exist_ok=True)
        if target_path.is_file():
            existing_bytes = target_path.read_bytes()
            existing_sha = hashlib.sha256(existing_bytes).hexdigest()
            return SecureDownloadResult(
                source_id=source_id,
                source_url=validated_url,
                final_url=validated_url,
                status="SKIPPED_EXISTS",
                local_file_path=str(
                    target_path.relative_to(self.config.medical_kb_dir)
                ).replace("\\", "/"),
                file_size_bytes=len(existing_bytes),
                decompressed_size_bytes=len(existing_bytes),
                file_sha256=existing_sha,
                redirect_count=0,
                downloaded_at_utc=now_utc,
            )

        if current_download_count >= self.config.max_document_downloads:
            return SecureDownloadResult(
                source_id=source_id,
                source_url=validated_url,
                final_url=validated_url,
                status="BLOCKED",
                file_size_bytes=0,
                decompressed_size_bytes=0,
                redirect_count=0,
                downloaded_at_utc=now_utc,
                error_reason="Maximum document download count reached.",
            )

        if current_collection_bytes >= self.config.max_total_collection_bytes:
            return SecureDownloadResult(
                source_id=source_id,
                source_url=validated_url,
                final_url=validated_url,
                status="BLOCKED",
                file_size_bytes=0,
                decompressed_size_bytes=0,
                redirect_count=0,
                downloaded_at_utc=now_utc,
                error_reason="Maximum total collection byte budget reached.",
            )

        last_error: str | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return self._attempt_download(
                    source_id=source_id,
                    start_url=validated_url,
                    document_format=document_format,
                    allowed_domains=allowed_tuple,
                    target_path=target_path,
                    current_collection_bytes=current_collection_bytes,
                )
            except (httpx.TimeoutException, httpx.TransportError) as error:
                cause = error.__cause__
                nested_cause = cause.__cause__ if cause is not None else None
                if isinstance(cause, SSRFSecurityError) or isinstance(
                    nested_cause, SSRFSecurityError
                ):
                    return SecureDownloadResult(
                        source_id=source_id,
                        source_url=validated_url,
                        final_url=validated_url,
                        status="BLOCKED",
                        file_size_bytes=0,
                        decompressed_size_bytes=0,
                        redirect_count=0,
                        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                        error_reason=str(error),
                    )
                last_error = f"{type(error).__name__}: {error}"
                if attempt >= self.config.max_retries:
                    break
            except (SSRFSecurityError, DownloadLimitError, SecureDownloadError) as error:
                return SecureDownloadResult(
                    source_id=source_id,
                    source_url=validated_url,
                    final_url=validated_url,
                    status="BLOCKED"
                    if isinstance(error, (SSRFSecurityError, DownloadLimitError))
                    else "FAILED",
                    file_size_bytes=0,
                    decompressed_size_bytes=0,
                    redirect_count=0,
                    downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                    error_reason=str(error),
                )

        return SecureDownloadResult(
            source_id=source_id,
            source_url=validated_url,
            final_url=validated_url,
            status="FAILED",
            file_size_bytes=0,
            decompressed_size_bytes=0,
            redirect_count=0,
            downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
            error_reason=last_error or "Download failed.",
        )

    def _attempt_download(
        self,
        *,
        source_id: str,
        start_url: str,
        document_format: str,
        allowed_domains: tuple[str, ...],
        target_path: Path,
        current_collection_bytes: int,
    ) -> SecureDownloadResult:
        ip_holder: list[str] = []
        transport = self._build_transport(allowed_domains, ip_holder)
        timeout = httpx.Timeout(
            self.config.request_timeout_seconds,
            connect=self.config.connect_timeout_seconds,
        )
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Encoding": "identity",
        }

        current_url = start_url
        redirect_count = 0

        with httpx.Client(
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            max_redirects=0,
        ) as client:
            while True:
                self._apply_rate_limit()
                with client.stream("GET", current_url, headers=headers) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        redirect_count += 1
                        if redirect_count > self.config.max_redirects:
                            raise DownloadLimitError(
                                f"Exceeded maximum redirect limit ({self.config.max_redirects})."
                            )
                        location = response.headers.get("Location")
                        if not location:
                            raise SSRFSecurityError(
                                "Redirect response missing Location header."
                            )
                        candidate_next = urljoin(current_url, location)
                        try:
                            current_url = validate_source_url(
                                candidate_next,
                                allowed_domains=allowed_domains,
                                field_name="redirect_url",
                            )
                        except SourceValidationError as error:
                            raise SSRFSecurityError(
                                f"Blocked unsafe redirect target: {error}"
                            ) from None
                        continue

                    if response.status_code != 200:
                        raise SecureDownloadError(
                            f"Unexpected HTTP status {response.status_code}"
                        )

                    raw_ct = response.headers.get("Content-Type")
                    media_type = _extract_media_type(raw_ct)
                    if media_type not in ALLOWED_CONTENT_TYPES[document_format]:
                        raise SecureDownloadError(
                            f"Unexpected Content-Type '{media_type}' for format '{document_format}'."
                        )

                    content_len_header = response.headers.get("Content-Length")
                    if content_len_header is not None:
                        try:
                            declared_len = int(content_len_header)
                        except ValueError:
                            raise SecureDownloadError("Invalid Content-Length header.") from None
                        if declared_len < 0:
                            raise SecureDownloadError("Negative Content-Length header.")
                        if declared_len > self.config.max_document_bytes:
                            raise DownloadLimitError(
                                f"Declared size ({declared_len} bytes) exceeds document limit."
                            )
                        if (
                            current_collection_bytes + declared_len
                            > self.config.max_total_collection_bytes
                        ):
                            raise DownloadLimitError(
                                "Declared size exceeds total collection limit."
                            )

                    return self._stream_to_target(
                        response=response,
                        source_id=source_id,
                        start_url=start_url,
                        final_url=current_url,
                        document_format=document_format,
                        media_type=media_type,
                        target_path=target_path,
                        current_collection_bytes=current_collection_bytes,
                        redirect_count=redirect_count,
                        resolved_ip=ip_holder[-1] if ip_holder else None,
                    )

    def _stream_to_target(
        self,
        *,
        response: httpx.Response,
        source_id: str,
        start_url: str,
        final_url: str,
        document_format: str,
        media_type: str,
        target_path: Path,
        current_collection_bytes: int,
        redirect_count: int,
        resolved_ip: str | None,
    ) -> SecureDownloadResult:
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.config.temp_dir),
            prefix=f".{source_id}_",
            suffix=".part",
        )
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        decompressed_bytes = 0
        first_chunk_checked = False

        try:
            with os.fdopen(fd, "wb") as handle:
                for chunk in response.iter_bytes(chunk_size=65536):
                    if not chunk:
                        continue
                    if not first_chunk_checked:
                        _quick_first_chunk_check(chunk, document_format)
                        first_chunk_checked = True

                    decompressed_bytes += len(chunk)
                    wire_bytes = max(response.num_bytes_downloaded, decompressed_bytes)

                    if wire_bytes > self.config.max_document_bytes:
                        raise DownloadLimitError(
                            "Downloaded stream exceeded max_document_bytes limit."
                        )
                    if decompressed_bytes > self.config.max_decompressed_bytes:
                        raise DownloadLimitError(
                            "Decompressed stream exceeded max_decompressed_bytes limit."
                        )
                    if (
                        current_collection_bytes + decompressed_bytes
                        > self.config.max_total_collection_bytes
                    ):
                        raise DownloadLimitError(
                            "Collection byte limit exceeded during download."
                        )

                    handle.write(chunk)
                    hasher.update(chunk)

            if decompressed_bytes == 0:
                raise SecureDownloadError("Downloaded file is empty (0 bytes).")

            if target_path.exists():
                raise SecureDownloadError(
                    f"Refusing to overwrite existing target file: {target_path.name}"
                )

            os.replace(tmp_path, target_path)
            wire_total = max(response.num_bytes_downloaded, decompressed_bytes)
            rel_path = str(
                target_path.relative_to(self.config.medical_kb_dir)
            ).replace("\\", "/")

            return SecureDownloadResult(
                source_id=source_id,
                source_url=start_url,
                final_url=final_url,
                status="DOWNLOADED",
                http_status=response.status_code,
                content_type=media_type,
                resolved_ip=resolved_ip,
                local_file_path=rel_path,
                file_size_bytes=wire_total,
                decompressed_size_bytes=decompressed_bytes,
                file_sha256=hasher.hexdigest(),
                redirect_count=redirect_count,
                downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

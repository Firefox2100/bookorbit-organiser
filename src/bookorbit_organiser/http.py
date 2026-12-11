"""Small authenticated HTTP transport with bounded retries."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Iterator, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class HttpError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def json(self) -> object:
        return json.loads(self.body)


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


class Transport:
    def __init__(self, timeout: int = 30, retries: int = 3):
        self.timeout = timeout
        self.retries = retries
        self._opener = build_opener(_NoRedirects())

    def request(self, method: str, url: str, headers: Mapping[str, str] | None = None, body: bytes | None = None) -> HttpResponse:
        request_headers = {"User-Agent": "bookorbit-organiser/0.1 (+read-only metadata client)"}
        request_headers.update(headers or {})
        request = Request(url, data=body, headers=request_headers, method=method)
        for attempt in range(self.retries):
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    return HttpResponse(response.status, dict(response.headers.items()), response.read())
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == self.retries:
                    raise HttpError(f"HTTP {exc.code} from remote service", exc.code) from exc
                retry_after = exc.headers.get("Retry-After")
                delay = min(float(retry_after), 10.0) if retry_after and retry_after.isdigit() else 2**attempt
            except (URLError, TimeoutError) as exc:
                if attempt + 1 == self.retries:
                    raise HttpError("Remote service was unavailable") from exc
                delay = 2**attempt
            time.sleep(delay)
        raise AssertionError("retry loop exhausted")

    def stream_sse(self, url: str, headers: Mapping[str, str] | None = None) -> Iterator[tuple[str | None, object]]:
        """Yield parsed JSON Server-Sent Events without buffering the complete search."""
        request_headers = {
            "User-Agent": "bookorbit-organiser/0.1 (+read-only metadata client)",
            "Accept": "text/event-stream",
        }
        request_headers.update(headers or {})
        request = Request(url, headers=request_headers, method="GET")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                event_name: str | None = None
                data_lines: list[str] = []
                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if line == "":
                        if data_lines:
                            try:
                                yield event_name, json.loads("\n".join(data_lines))
                            except json.JSONDecodeError as exc:
                                raise HttpError("Remote service returned malformed SSE JSON") from exc
                        event_name = None
                        data_lines = []
                    elif line.startswith("event:"):
                        event_name = line[6:].strip() or None
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    try:
                        yield event_name, json.loads("\n".join(data_lines))
                    except json.JSONDecodeError as exc:
                        raise HttpError("Remote service returned malformed SSE JSON") from exc
        except HTTPError as exc:
            raise HttpError(f"HTTP {exc.code} from remote service", exc.code) from exc
        except (URLError, TimeoutError) as exc:
            raise HttpError("Remote metadata search was unavailable") from exc

    def download(self, url: str, destination: Path, headers: Mapping[str, str], *, maximum_bytes: int, expected_bytes: int | None = None) -> tuple[str, int]:
        """Stream one response to a new file and return its SHA-256 and size."""
        request_headers = {"User-Agent": "bookorbit-organiser/0.1 (+read-only metadata client)"}
        request_headers.update(headers)
        request = Request(url, headers=request_headers, method="GET")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                declared = response.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > maximum_bytes:
                    raise HttpError("Remote artifact exceeds the configured size limit")
                digest = hashlib.sha256()
                size = 0
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as output:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > maximum_bytes:
                            raise HttpError("Remote artifact exceeds the configured size limit")
                        digest.update(chunk)
                        output.write(chunk)
        except HTTPError as exc:
            destination.unlink(missing_ok=True)
            raise HttpError(f"HTTP {exc.code} from remote service", exc.code) from exc
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        if expected_bytes is not None and size != expected_bytes:
            destination.unlink(missing_ok=True)
            raise HttpError(f"Downloaded size {size} did not match expected size {expected_bytes}")
        return digest.hexdigest(), size


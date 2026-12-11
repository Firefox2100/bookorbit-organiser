"""Read-only client for the unstable BookOrbit integration API."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Iterator, Mapping
from urllib.parse import urlencode

from .http import Transport


class ProtocolError(RuntimeError):
    """BookOrbit returned an unexpected response contract."""


@dataclass(frozen=True, slots=True)
class DockPage:
    items: tuple[Mapping[str, object], ...]
    page: int
    size: int
    total: int


@dataclass(frozen=True, slots=True)
class MetadataSearchResult:
    candidates: tuple[Mapping[str, object], ...]
    provider_outcomes: Mapping[str, str]


class BookOrbitClient:
    def __init__(self, base_url: str, api_key: str, transport: Transport):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        self.transport = transport

    def health(self) -> Mapping[str, object]:
        payload = self.transport.request("GET", f"{self.base_url}/api/v1/health", {"Accept": "application/json"}).json()
        if not isinstance(payload, dict):
            raise ProtocolError("Health response was not an object")
        return payload

    def list_dock_page(self, page: int, limit: int, *, sort: str = "createdAt", order: str = "asc", search: str | None = None) -> DockPage:
        query: dict[str, object] = {"page": page, "limit": limit, "sort": sort, "order": order}
        if search:
            query["search"] = search
        payload = self.transport.request("GET", f"{self.base_url}/api/v1/book-dock/files?{urlencode(query)}", self._headers).json()
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ProtocolError("Dock page response did not contain an items list")
        try:
            return DockPage(tuple(payload["items"]), int(payload["page"]), int(payload["size"]), int(payload["total"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError("Dock page response had invalid pagination") from exc

    def iter_dock_pages(self, limit: int, *, max_pages: int | None = None) -> Iterator[DockPage]:
        page_number = 1
        seen = 0
        while max_pages is None or page_number <= max_pages:
            page = self.list_dock_page(page_number, limit)
            yield page
            seen += len(page.items)
            if not page.items or seen >= page.total:
                break
            page_number += 1

    def get_dock_item(self, item_id: int) -> Mapping[str, object]:
        payload = self.transport.request("GET", f"{self.base_url}/api/v1/book-dock/files/{item_id}?readAlong=true", self._headers).json()
        if not isinstance(payload, dict):
            raise ProtocolError("Dock item response was not an object")
        return payload

    def update_dock_metadata(self, item_id: int, metadata: Mapping[str, object]) -> Mapping[str, object]:
        body = json.dumps({"selectedMetadata": metadata}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        payload = self.transport.request(
            "PATCH", f"{self.base_url}/api/v1/book-dock/files/{item_id}",
            {**self._headers, "Content-Type": "application/json"}, body,
        ).json()
        if not isinstance(payload, dict):
            raise ProtocolError("Updated dock item response was not an object")
        return payload

    def list_metadata_providers(self) -> tuple[Mapping[str, object], ...]:
        payload = self.transport.request("GET", f"{self.base_url}/api/v1/metadata-fetch/providers", self._headers).json()
        if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
            raise ProtocolError("Metadata provider response was not a list of objects")
        return tuple(payload)

    def search_metadata(
        self,
        *,
        title: str | None = None,
        author: str | None = None,
        isbn: str | None = None,
        media_kind: str | None = None,
        providers: tuple[str, ...] = (),
        results_per_provider: int = 5,
        fresh: bool = False,
    ) -> MetadataSearchResult:
        if not any(value and value.strip() for value in (title, author, isbn)):
            raise ValueError("Metadata search requires a title, author, or ISBN")
        if not 1 <= results_per_provider <= 50:
            raise ValueError("results_per_provider must be between 1 and 50")
        query: dict[str, object] = {"resultsPerProvider": results_per_provider}
        if title:
            query["title"] = title
        if author:
            query["author"] = author
        if isbn:
            query["isbn"] = isbn
        if media_kind:
            query["mediaKind"] = media_kind
        if providers:
            query["providers"] = ",".join(providers)
        if fresh:
            query["cache"] = "refresh"
        url = f"{self.base_url}/api/v1/metadata-fetch/stream?{urlencode(query)}"
        candidates: list[Mapping[str, object]] = []
        outcomes: dict[str, str] = {}
        for _, payload in self.transport.stream_sse(url, self._headers):
            if not isinstance(payload, dict):
                raise ProtocolError("Metadata search event was not an object")
            provider = payload.get("provider")
            outcome = payload.get("outcome")
            if isinstance(provider, str) and isinstance(outcome, str):
                outcomes[provider] = outcome
            elif isinstance(provider, str):
                candidates.append(payload)
            else:
                raise ProtocolError("Metadata search event lacked a provider")
        return MetadataSearchResult(tuple(candidates), outcomes)


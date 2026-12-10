"""Read-only client for the unstable BookOrbit integration API."""

from __future__ import annotations

from dataclasses import dataclass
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


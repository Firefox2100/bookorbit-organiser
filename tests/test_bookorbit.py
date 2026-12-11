from __future__ import annotations

import json
import unittest

from bookorbit_organiser.bookorbit import BookOrbitClient, ProtocolError
from bookorbit_organiser.http import HttpResponse


class FakeTransport:
    def __init__(self, payloads: list[dict[str, object]]):
        self.payloads = iter(payloads)
        self.urls: list[str] = []
        self.requests: list[tuple[str, str, object, object]] = []

    def request(self, method: str, url: str, headers=None, body=None) -> HttpResponse:
        self.urls.append(url)
        self.requests.append((method, url, headers, body))
        payload = next(self.payloads)
        return HttpResponse(200, {}, json.dumps(payload).encode())


class FakeSearchTransport(FakeTransport):
    def __init__(self, events: list[tuple[str | None, object]]):
        super().__init__([])
        self.events = events

    def stream_sse(self, url: str, headers=None):
        self.urls.append(url)
        yield from self.events


class BookOrbitClientTests(unittest.TestCase):
    def test_iterates_pages_without_accumulating_them(self) -> None:
        transport = FakeTransport([
            {"items": [{"id": 1}, {"id": 2}], "page": 1, "size": 2, "total": 3},
            {"items": [{"id": 3}], "page": 2, "size": 1, "total": 3},
        ])
        client = BookOrbitClient("https://example.invalid", "secret", transport)  # type: ignore[arg-type]

        pages = list(client.iter_dock_pages(2))

        self.assertEqual([page.page for page in pages], [1, 2])
        self.assertIn("page=2", transport.urls[1])
        self.assertNotIn("secret", repr(transport.urls))

    def test_rejects_invalid_page_shape(self) -> None:
        client = BookOrbitClient(
            "https://example.invalid",
            "secret",
            FakeTransport([{"items": "not-a-list"}]),  # type: ignore[arg-type]
        )
        with self.assertRaises(ProtocolError):
            client.list_dock_page(1, 10)

    def test_search_metadata_encodes_query_and_separates_status_events(self) -> None:
        transport = FakeSearchTransport([
            (None, {"provider": "synthetic", "id": "record-1", "title": "Synthetic Title"}),
            ("provider-status", {"provider": "synthetic", "outcome": "success"}),
        ])
        client = BookOrbitClient("https://example.invalid", "secret", transport)  # type: ignore[arg-type]

        result = client.search_metadata(
            title="Synthetic Title", author="Synthetic Author", media_kind="ebook",
            providers=("synthetic",), results_per_provider=3,
        )

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.provider_outcomes, {"synthetic": "success"})
        self.assertIn("title=Synthetic+Title", transport.urls[0])
        self.assertIn("providers=synthetic", transport.urls[0])
        self.assertNotIn("secret", transport.urls[0])

    def test_search_metadata_requires_a_search_term(self) -> None:
        client = BookOrbitClient("https://example.invalid", "secret", FakeSearchTransport([]))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.search_metadata()

    def test_updates_only_selected_metadata(self) -> None:
        transport = FakeTransport([{"id": 42, "selectedMetadata": {"title": "Synthetic"}}])
        client = BookOrbitClient("https://example.invalid", "secret", transport)  # type: ignore[arg-type]

        result = client.update_dock_metadata(42, {"title": "Synthetic"})

        method, url, _, body = transport.requests[0]
        self.assertEqual(method, "PATCH")
        self.assertTrue(url.endswith("/api/v1/book-dock/files/42"))
        self.assertEqual(json.loads(body), {"selectedMetadata": {"title": "Synthetic"}})
        self.assertEqual(result["id"], 42)


if __name__ == "__main__":
    unittest.main()


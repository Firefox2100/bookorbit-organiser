from __future__ import annotations

import json
import unittest

from bookorbit_organiser.bookorbit import BookOrbitClient, ProtocolError
from bookorbit_organiser.http import HttpResponse


class FakeTransport:
    def __init__(self, payloads: list[dict[str, object]]):
        self.payloads = iter(payloads)
        self.urls: list[str] = []

    def request(self, method: str, url: str, headers=None, body=None) -> HttpResponse:
        self.urls.append(url)
        payload = next(self.payloads)
        return HttpResponse(200, {}, json.dumps(payload).encode())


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


if __name__ == "__main__":
    unittest.main()


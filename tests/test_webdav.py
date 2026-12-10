from __future__ import annotations

import unittest

from bookorbit_organiser.http import HttpResponse
from bookorbit_organiser.webdav import WebDavClient


class FakeTransport:
    def request(self, method: str, url: str, headers=None, body=None) -> HttpResponse:
        xml = b"""<?xml version="1.0"?>
<d:multistatus xmlns:d="DAV:"><d:response><d:href>/dock/</d:href><d:propstat><d:prop>
<d:resourcetype><d:collection/></d:resourcetype><d:getetag>fixture-etag</d:getetag>
<d:getlastmodified>Mon, 01 Jan 2024 00:00:00 GMT</d:getlastmodified>
</d:prop></d:propstat></d:response></d:multistatus>"""
        return HttpResponse(207, {}, xml)


class EscapingTransport:
    def request(self, method: str, url: str, headers=None, body=None) -> HttpResponse:
        xml = b'''<d:multistatus xmlns:d="DAV:"><d:response><d:href>/dock-evil/</d:href>
<d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat>
</d:response></d:multistatus>'''
        return HttpResponse(207, {}, xml)


class WebDavTests(unittest.TestCase):
    def test_root_depth_zero_response(self) -> None:
        client = WebDavClient("https://example.invalid", "/dock", "user", "secret", FakeTransport())  # type: ignore[arg-type]
        resource = client.stat_root()
        self.assertTrue(resource.is_collection)
        self.assertEqual(resource.etag, "fixture-etag")

    def test_similar_prefix_does_not_escape_root(self) -> None:
        client = WebDavClient("https://example.invalid", "/dock", "user", "secret", EscapingTransport())  # type: ignore[arg-type]
        with self.assertRaisesRegex(RuntimeError, "outside"):
            client.stat_root()


if __name__ == "__main__":
    unittest.main()


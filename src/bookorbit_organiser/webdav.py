"""Read-only, root-constrained WebDAV metadata client."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from posixpath import normpath
from urllib.parse import quote, unquote, urlparse
import xml.etree.ElementTree as ET

from .http import Transport


DAV = "{DAV:}"


@dataclass(frozen=True, slots=True)
class WebDavResource:
    href: str
    etag: str | None
    content_length: int | None
    last_modified: str | None
    is_collection: bool


class WebDavClient:
    def __init__(self, base_url: str, root: str, username: str, password: str, transport: Transport):
        self.base_url = base_url.rstrip("/")
        self._origin = urlparse(self.base_url)
        self.root = "/" + normpath(root).lstrip("/")
        if self.root == "/.":
            self.root = "/"
        token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        self._headers = {"Authorization": f"Basic {token}"}
        self.transport = transport

    def stat_root(self) -> WebDavResource:
        return self.stat("")

    def stat(self, relative_path: str) -> WebDavResource:
        url = self._url(relative_path)
        body = b"""<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:"><d:prop><d:resourcetype/><d:getetag/><d:getcontentlength/><d:getlastmodified/></d:prop></d:propfind>"""
        headers = {**self._headers, "Depth": "0", "Content-Type": "application/xml; charset=utf-8"}
        response = self.transport.request("PROPFIND", url, headers, body)
        resources = self._parse_multistatus(response.body)
        if not resources:
            raise RuntimeError("WebDAV response contained no resource")
        return resources[0]

    def list(self, relative_path: str) -> tuple[WebDavResource, ...]:
        url = self._url(relative_path)
        body = b"""<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:"><d:prop><d:resourcetype/><d:getetag/><d:getcontentlength/><d:getlastmodified/></d:prop></d:propfind>"""
        headers = {**self._headers, "Depth": "1", "Content-Type": "application/xml; charset=utf-8"}
        response = self.transport.request("PROPFIND", url, headers, body)
        resources = self._parse_multistatus(response.body)
        base = normpath(urlparse(self._url(relative_path)).path)
        return tuple(resource for resource in resources if normpath(resource.href) != base)

    def _parse_multistatus(self, body: bytes) -> tuple[WebDavResource, ...]:
        root = ET.fromstring(body)
        resources: list[WebDavResource] = []
        for entry in root.findall(f"{DAV}response"):
            resource = self._parse_entry(entry)
            if resource is not None:
                resources.append(resource)
        return tuple(resources)

    def _parse_entry(self, entry: ET.Element) -> WebDavResource | None:
        href = unquote(entry.findtext(f"{DAV}href") or "")
        parsed = urlparse(href)
        if parsed.scheme and (parsed.scheme, parsed.netloc) != (self._origin.scheme, self._origin.netloc):
            raise RuntimeError("WebDAV returned a resource on another origin")
        href_path = parsed.path if parsed.scheme else href
        normalized_href = normpath(href_path)
        normalized_root = normpath(self.root)
        if normalized_href != normalized_root and not normalized_href.startswith(normalized_root.rstrip("/") + "/"):
            raise RuntimeError("WebDAV returned a resource outside the configured root")
        prop = entry.find(f".//{DAV}prop")
        if prop is None:
            return None
        length = prop.findtext(f"{DAV}getcontentlength")
        resource_type = prop.find(f"{DAV}resourcetype")
        return WebDavResource(
            href=href_path,
            etag=prop.findtext(f"{DAV}getetag"),
            content_length=int(length) if length and length.isdigit() else None,
            last_modified=prop.findtext(f"{DAV}getlastmodified"),
            is_collection=resource_type is not None and resource_type.find(f"{DAV}collection") is not None,
        )

    def download(self, relative_path: str, destination: Path, *, maximum_bytes: int, expected_bytes: int | None, etag: str | None) -> tuple[str, int]:
        headers = dict(self._headers)
        if etag:
            headers["If-Match"] = etag
        return self.transport.download(
            self._url(relative_path), destination, headers,
            maximum_bytes=maximum_bytes, expected_bytes=expected_bytes,
        )

    def _url(self, relative_path: str) -> str:
        clean = normpath("/" + relative_path).lstrip("/")
        if clean == ".":
            clean = ""
        encoded = "/".join(quote(segment, safe="") for segment in clean.split("/") if segment)
        root = self.root.rstrip("/")
        return f"{self.base_url}{root}/{encoded}".rstrip("/") + ("/" if not encoded else "")


"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .bookorbit import BookOrbitClient
from .acquisition import WebDavArtifactSource
from .config import ConfigurationError, Settings
from .database import Database
from .http import HttpError, Transport
from .webdav import WebDavClient
from .parsers import CalibreEbookParser


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bookorbit-organiser")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check configuration and read-only connectivity")
    sync = sub.add_parser("sync", help="snapshot paginated Book Dock records")
    sync.add_argument("--max-pages", type=int, help="stop after this many pages; does not mark missing records")
    acquire = sub.add_parser("acquire", help="download one selected primary artifact into the private cache")
    acquire.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    parse = sub.add_parser("parse", help="extract metadata and text from one acquired artifact")
    parse.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    return parser


def _services(settings: Settings) -> tuple[BookOrbitClient, Database, Transport]:
    transport = Transport(timeout=settings.timeout_seconds)
    return BookOrbitClient(settings.bookorbit_url, settings.bookorbit_api_key, transport), Database(settings.database_path), transport


def doctor(settings: Settings) -> int:
    client, database, transport = _services(settings)
    database.migrate()
    try:
        health = client.health()
        first_page = client.list_dock_page(1, min(settings.page_size, 2))
    except HttpError as exc:
        raise RuntimeError(f"BookOrbit API check failed: {exc}") from exc
    result: dict[str, object] = {
        "bookorbit": health.get("status", "unknown"),
        "dock_items_visible": first_page.total,
        "database": "ok",
        "artifact_source": settings.artifact_source,
    }
    if settings.artifact_source == "local":
        result["artifact_root"] = "ok" if settings.dock_path and settings.dock_path.is_dir() else "unavailable"
    else:
        assert settings.webdav_url and settings.webdav_root and settings.webdav_username and settings.webdav_password
        try:
            resource = WebDavClient(settings.webdav_url, settings.webdav_root, settings.webdav_username, settings.webdav_password, transport).stat_root()
        except HttpError as exc:
            raise RuntimeError(f"WebDAV check failed: {exc}") from exc
        result["artifact_root"] = "ok" if resource.is_collection else "not-a-collection"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("artifact_root") == "ok" else 1


def sync(settings: Settings, max_pages: int | None) -> int:
    if max_pages is not None and max_pages <= 0:
        raise ConfigurationError("--max-pages must be positive")
    client, database, _ = _services(settings)
    database.migrate()
    run_id = database.begin_sync()
    pages = items = 0
    for page in client.iter_dock_pages(settings.page_size, max_pages=max_pages):
        items += database.store_page(run_id, page.items)
        pages += 1
        print(f"stored page {page.page}: {len(page.items)} items", file=sys.stderr)
    database.complete_sync(run_id, full_scan=max_pages is None)
    print(json.dumps({"run_id": run_id, "pages": pages, "items": items, "full_scan": max_pages is None}))
    return 0


def acquire(settings: Settings, item_id: int) -> int:
    if settings.artifact_source != "webdav":
        raise ConfigurationError("The acquire command currently requires the WebDAV artifact source")
    client, database, transport = _services(settings)
    database.migrate()
    item = client.get_dock_item(item_id)
    run_id = database.begin_sync()
    database.store_page(run_id, [item])
    database.complete_sync(run_id, full_scan=False)
    assert settings.webdav_url and settings.webdav_root and settings.webdav_username and settings.webdav_password
    webdav = WebDavClient(settings.webdav_url, settings.webdav_root, settings.webdav_username, settings.webdav_password, transport)
    source = WebDavArtifactSource(webdav, settings.cache_path, settings.maximum_artifact_bytes)
    resolved = source.resolve_primary(item)
    artifact = source.acquire(resolved)
    database.record_artifact(artifact)
    print(json.dumps({
        "item_id": item_id,
        "format": artifact.resolved.format,
        "size": artifact.size,
        "sha256": artifact.sha256,
        "cache_path": str(artifact.path),
    }, indent=2, sort_keys=True))
    return 0


def parse_item(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    artifact = database.latest_artifact(item_id)
    if artifact is None:
        raise RuntimeError(f"No acquired artifact exists for item {item_id}")
    format = artifact["format"]
    if not isinstance(format, str):
        raise RuntimeError("Acquired artifact has no format")
    output = settings.extracted_path / artifact["sha256"]
    parsed = CalibreEbookParser().parse(Path(artifact["cache_path"]), format, output)
    database.record_extracted_document(artifact["id"], parsed)
    print(json.dumps({
        "item_id": item_id,
        "format": parsed.format,
        "metadata_fields": sorted(parsed.metadata),
        "text_characters": parsed.text_characters,
        "text_lines": parsed.text_lines,
        "replacement_characters": parsed.replacement_characters,
    }, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.command == "doctor":
            return doctor(settings)
        if args.command == "sync":
            return sync(settings, args.max_pages)
        if args.command == "acquire":
            return acquire(settings, args.item)
        if args.command == "parse":
            return parse_item(settings, args.item)
        return 2
    except (ConfigurationError, HttpError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


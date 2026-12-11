"""Resolve API-only dock records to stable WebDAV artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Mapping

from .http import HttpError
from .webdav import WebDavClient, WebDavResource


class ArtifactResolutionError(RuntimeError):
    """A dock item cannot be mapped to exactly one safe remote resource."""


@dataclass(frozen=True, slots=True)
class ResolvedArtifact:
    item_id: int
    file_name: str
    relative_path: str
    role: str
    format: str | None
    expected_size: int | None
    remote: WebDavResource


@dataclass(frozen=True, slots=True)
class AcquiredArtifact:
    resolved: ResolvedArtifact
    path: Path
    sha256: str
    size: int


class WebDavArtifactSource:
    def __init__(self, client: WebDavClient, cache_root: Path, maximum_bytes: int = 4 * 1024 * 1024 * 1024):
        self.client = client
        self.cache_root = cache_root
        self.maximum_bytes = maximum_bytes

    def resolve_primary(self, item: Mapping[str, object]) -> ResolvedArtifact:
        item_id = item.get("id")
        file_name = item.get("fileName")
        if not isinstance(item_id, int) or not isinstance(file_name, str):
            raise ArtifactResolutionError("Dock item has no valid id or filename")
        members = item.get("unitFiles")
        member_list = members if isinstance(members, list) else []
        primary = next((m for m in member_list if isinstance(m, dict) and m.get("fileName") == file_name), None)
        if primary is None:
            primary = {"fileName": file_name, "fileSize": item.get("fileSize"), "format": item.get("format"), "role": "content"}

        candidates = [file_name]
        if member_list:
            stem = Path(file_name).stem
            if " - " in stem:
                title_hint, suffix = (part.strip() for part in stem.rsplit(" - ", 1))
                if suffix:
                    candidates.append(str(PurePosixPath(suffix) / file_name))
                    try:
                        parent = self.client.stat(suffix)
                    except HttpError as exc:
                        if exc.status != 404:
                            raise
                    else:
                        if parent.is_collection:
                            normalized_title = _match_key(title_hint)
                            for child in self.client.list(suffix):
                                if not child.is_collection:
                                    continue
                                child_name = PurePosixPath(child.href.rstrip("/")).name
                                normalized_child = _match_key(child_name)
                                if normalized_title and (
                                    normalized_child.startswith(normalized_title)
                                    or normalized_title.startswith(normalized_child)
                                ):
                                    candidates.append(str(PurePosixPath(suffix) / child_name / file_name))
            candidates.append(str(PurePosixPath(stem) / file_name))

        found: list[tuple[str, WebDavResource]] = []
        for candidate in dict.fromkeys(candidates):
            try:
                remote = self.client.stat(candidate)
            except HttpError as exc:
                if exc.status == 404:
                    continue
                raise
            if not remote.is_collection:
                found.append((candidate, remote))
        if not found:
            raise ArtifactResolutionError("No safe WebDAV path matched the dock item")
        if len(found) > 1:
            raise ArtifactResolutionError("Multiple WebDAV paths matched the dock item")
        relative_path, remote = found[0]
        expected_size = primary.get("fileSize")
        return ResolvedArtifact(
            item_id=item_id,
            file_name=file_name,
            relative_path=relative_path,
            role=str(primary.get("role") or "content"),
            format=str(primary["format"]) if primary.get("format") else None,
            expected_size=expected_size if isinstance(expected_size, int) else None,
            remote=remote,
        )

    def acquire(self, resolved: ResolvedArtifact) -> AcquiredArtifact:
        expected = resolved.expected_size or resolved.remote.content_length
        self.cache_root.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix="download-", suffix=".partial", dir=self.cache_root)
        os.close(fd)
        temporary = Path(temporary_name)
        temporary.unlink()
        try:
            sha256, size = self.client.download(
                resolved.relative_path,
                temporary,
                maximum_bytes=self.maximum_bytes,
                expected_bytes=expected,
                etag=resolved.remote.etag,
            )
            target = self.cache_root / sha256[:2] / sha256
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                temporary.unlink(missing_ok=True)
            else:
                temporary.replace(target)
            return AcquiredArtifact(resolved, target, sha256, size)
        finally:
            temporary.unlink(missing_ok=True)


def _match_key(value: str) -> str:
    value = re.sub(r"\s*\(\d+\)\s*$", "", value)
    return "".join(character for character in value.casefold() if character.isalnum())

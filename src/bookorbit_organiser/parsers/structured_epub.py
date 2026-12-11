"""Safe structural extraction from a Calibre-normalized EPUB."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path, PurePosixPath
import posixpath
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

class StructuredEpubError(RuntimeError):
    """The normalized EPUB is malformed or exceeds safety limits."""


CONTAINER_NS = "{urn:oasis:names:tc:opendocument:xmlns:container}"
OPF_NS = "{http://www.idpf.org/2007/opf}"
BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
MAX_MEMBERS = 20_000
MAX_EXPANDED_BYTES = 1024 * 1024 * 1024
MAX_SECTIONS = 20_000


@dataclass(frozen=True, slots=True)
class EbookSection:
    index: int
    document: str
    heading: str | None
    text: str
    hint: str | None


def extract_structured_epub(epub_path: Path, output_path: Path) -> tuple[int, int]:
    try:
        with ZipFile(epub_path) as archive:
            _validate_archive(archive)
            opf_path = _opf_path(archive)
            spine = _spine_paths(archive, opf_path)
            sections: list[EbookSection] = []
            for document in spine:
                sections.extend(_document_sections(archive, document, len(sections)))
                if len(sections) > MAX_SECTIONS:
                    raise StructuredEpubError("EPUB contains too many sections")
    except (BadZipFile, KeyError, ET.ParseError) as exc:
        raise StructuredEpubError("Calibre produced an invalid structured EPUB") from exc
    output_path.write_text(
        json.dumps([asdict(section) for section in sections], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(sections), len(spine)


def load_sections(path: Path) -> list[EbookSection]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise StructuredEpubError("Structured section file is invalid")
    return [EbookSection(**item) for item in payload]


def _validate_archive(archive: ZipFile) -> None:
    members = archive.infolist()
    if len(members) > MAX_MEMBERS:
        raise StructuredEpubError("EPUB contains too many archive members")
    expanded = 0
    for member in members:
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise StructuredEpubError("EPUB contains an unsafe archive path")
        expanded += member.file_size
        if expanded > MAX_EXPANDED_BYTES:
            raise StructuredEpubError("EPUB expanded size exceeds the safety limit")


def _opf_path(archive: ZipFile) -> str:
    root = ET.fromstring(archive.read("META-INF/container.xml"))
    rootfile = root.find(f".//{CONTAINER_NS}rootfile")
    if rootfile is None or not rootfile.get("full-path"):
        raise StructuredEpubError("EPUB container has no OPF rootfile")
    return _safe_member(rootfile.get("full-path") or "")


def _spine_paths(archive: ZipFile, opf_path: str) -> list[str]:
    root = ET.fromstring(archive.read(opf_path))
    manifest: dict[str, str] = {}
    for item in root.findall(f".//{OPF_NS}manifest/{OPF_NS}item"):
        if item.get("id") and item.get("href") and item.get("media-type") in {"application/xhtml+xml", "text/html"}:
            manifest[item.get("id") or ""] = item.get("href") or ""
    base = posixpath.dirname(opf_path)
    paths: list[str] = []
    for itemref in root.findall(f".//{OPF_NS}spine/{OPF_NS}itemref"):
        href = manifest.get(itemref.get("idref") or "")
        if href:
            paths.append(_safe_member(posixpath.join(base, href.split("#", 1)[0])))
    return paths


def _safe_member(value: str) -> str:
    normalized = posixpath.normpath(value)
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise StructuredEpubError("EPUB references an unsafe path")
    return normalized


def _document_sections(archive: ZipFile, document: str, start_index: int) -> list[EbookSection]:
    root = ET.fromstring(archive.read(document))
    body = next((element for element in root.iter() if _local_name(element.tag) == "body"), root)
    sections: list[EbookSection] = []
    heading: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        nonlocal chunks
        text = "\n".join(chunk for chunk in chunks if chunk).strip()
        if text:
            sections.append(EbookSection(start_index + len(sections), document, heading, text, _section_hint(heading, text)))
        chunks = []

    for element in body.iter():
        tag = _local_name(element.tag)
        if tag not in BLOCK_TAGS:
            continue
        text = " ".join("".join(element.itertext()).split())
        if not text:
            continue
        if tag in HEADING_TAGS:
            flush()
            heading = text[:300]
        else:
            chunks.append(text)
    flush()
    if not sections:
        text = " ".join("".join(body.itertext()).split())
        if text:
            sections.append(EbookSection(start_index, document, None, text, _section_hint(None, text)))
    return sections


def _section_hint(heading: str | None, text: str) -> str | None:
    sample = f"{heading or ''} {text[:500]}".casefold()
    hints = (
        ("title", ("书名", "書名", "title page")),
        ("copyright", ("版权", "版權", "copyright", "isbn", "出版社")),
        ("contents", ("目录", "目錄", "table of contents", "contents")),
        ("colophon", ("版权页", "版權頁", "colophon", "出版说明", "出版說明")),
    )
    for hint, markers in hints:
        if any(marker in sample for marker in markers):
            return hint
    return None


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


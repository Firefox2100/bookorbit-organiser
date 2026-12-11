"""Canonical, provenance-rich evidence built from untrusted book inputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections import deque
from collections import Counter
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence
import unicodedata

from .parsers.structured_epub import EbookSection, load_sections


EVIDENCE_MODEL_VERSION = "1"


class SourceClass(StrEnum):
    CONTENT = "content"
    STRUCTURE = "structure"
    EMBEDDED_FILE = "embedded_file"
    BOOKORBIT_REPORTED = "bookorbit_reported"
    BOOKORBIT_SELECTED = "bookorbit_selected"
    BOOKORBIT_FETCHED = "bookorbit_fetched"


SOURCE_RANK: dict[SourceClass, int] = {
    SourceClass.CONTENT: 100,
    SourceClass.STRUCTURE: 90,
    SourceClass.EMBEDDED_FILE: 70,
    SourceClass.BOOKORBIT_REPORTED: 45,
    SourceClass.BOOKORBIT_SELECTED: 40,
    SourceClass.BOOKORBIT_FETCHED: 25,
}


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    field: str
    value: object
    normalized_value: object
    source: SourceClass
    source_rank: int
    locator: str
    method: str
    confidence: float
    artifact_sha256: str
    warnings: tuple[str, ...] = ()
    conflict_group: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    model_version: str
    item_id: int
    artifact_sha256: str
    evidence: tuple[Evidence, ...]
    conflicts: Mapping[str, tuple[str, ...]]


FIELD_ALIASES = {
    "publishedDate": "published_date",
    "publishedYear": "published_year",
    "originalPublishedYear": "original_published_year",
    "pageCount": "page_count",
    "isbn10": "isbn10",
    "isbn13": "isbn13",
    "seriesName": "series_name",
    "seriesIndex": "series_index",
    "durationSeconds": "duration_seconds",
}


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def normalize_language(value: str) -> str:
    key = normalize_text(value).casefold().replace("_", "-")
    aliases = {
        "chi": "zh", "zho": "zh", "chinese": "zh", "cmn": "zh",
        "zh-cn": "zh-CN", "zh-hans": "zh-Hans", "zh-tw": "zh-TW", "zh-hant": "zh-Hant",
        "eng": "en", "english": "en", "tha": "th", "thai": "th",
    }
    return aliases.get(key, key)


def normalize_isbn(value: str) -> str | None:
    candidate = re.sub(r"[^0-9Xx]", "", value)
    if len(candidate) == 10:
        total = sum((10 - index) * (10 if char.upper() == "X" else int(char)) for index, char in enumerate(candidate))
        return candidate.upper() if total % 11 == 0 else None
    if len(candidate) == 13:
        total = sum(int(char) * (1 if index % 2 == 0 else 3) for index, char in enumerate(candidate[:12]))
        check = (10 - total % 10) % 10
        return candidate if check == int(candidate[-1]) else None
    return None


def normalize_value(field: str, value: object) -> object:
    if isinstance(value, str):
        if field == "language":
            return normalize_language(value)
        if field in {"isbn10", "isbn13", "isbn"}:
            return normalize_isbn(value) or normalize_text(value)
        return normalize_text(value).casefold()
    if isinstance(value, list):
        return [normalize_value(field, item) for item in value]
    return value


def build_evidence_bundle(
    *, item_id: int, artifact_sha256: str, artifact_format: str,
    artifact_size: int, dock_item: Mapping[str, object], manifest: Mapping[str, object],
    text_path: Path, sections_path: Path | None = None,
) -> EvidenceBundle:
    evidence: list[Evidence] = []
    add = lambda field, value, source, locator, method, confidence, warnings=(): evidence.append(
        _make_evidence(field, value, source, locator, method, confidence, artifact_sha256, warnings)
    )

    add("format", artifact_format, SourceClass.STRUCTURE, "artifact", "artifact_inventory", 1.0)
    add("file_size", artifact_size, SourceClass.STRUCTURE, "artifact", "artifact_inventory", 1.0)
    for field in ("text_characters", "text_lines", "replacement_characters"):
        value = manifest.get(field)
        if isinstance(value, int):
            add(field, value, SourceClass.STRUCTURE, "extracted_document", "parser_statistics", 1.0)

    parsed_metadata = manifest.get("metadata")
    if isinstance(parsed_metadata, dict):
        _add_embedded(evidence, parsed_metadata, artifact_sha256)

    for api_key, source in (
        ("embeddedMetadata", SourceClass.BOOKORBIT_REPORTED),
        ("selectedMetadata", SourceClass.BOOKORBIT_SELECTED),
        ("fetchedMetadata", SourceClass.BOOKORBIT_FETCHED),
    ):
        values = dock_item.get(api_key)
        if isinstance(values, dict):
            _add_bookorbit(evidence, values, source, api_key, artifact_sha256)

    evidence.extend(extract_content_evidence(text_path, artifact_sha256))
    if sections_path and sections_path.is_file():
        evidence.extend(extract_section_evidence(load_sections(sections_path), artifact_sha256))
    deduplicated = _deduplicate(evidence)
    marked, conflicts = _mark_conflicts(deduplicated)
    return EvidenceBundle(EVIDENCE_MODEL_VERSION, item_id, artifact_sha256, tuple(marked), conflicts)


def _add_embedded(target: list[Evidence], metadata: Mapping[str, object], sha256: str) -> None:
    mapping = {
        "title": "title", "creator": "authors", "language": "language",
        "publisher": "publisher", "date": "published_date", "subject": "genres",
        "description": "description", "identifier": "identifiers",
    }
    for raw_field, canonical in mapping.items():
        raw = metadata.get(raw_field)
        if not isinstance(raw, list) or not raw:
            continue
        value: object = raw if canonical in {"authors", "genres", "identifiers"} else raw[0]
        warnings = ("identifier_type_unverified",) if canonical == "identifiers" else ()
        target.append(_make_evidence(canonical, value, SourceClass.EMBEDDED_FILE, f"opf:dc:{raw_field}", "calibre_opf", 0.7, sha256, warnings))
        if canonical == "identifiers":
            for identifier in raw:
                if isinstance(identifier, str) and (isbn := normalize_isbn(identifier)):
                    field = "isbn13" if len(isbn) == 13 else "isbn10"
                    target.append(_make_evidence(field, isbn, SourceClass.EMBEDDED_FILE, "opf:dc:identifier", "isbn_checksum", 0.85, sha256))


def _add_bookorbit(target: list[Evidence], metadata: Mapping[str, object], source: SourceClass, locator: str, sha256: str) -> None:
    for raw_field, value in metadata.items():
        if value is None or value == "" or value == []:
            continue
        field = FIELD_ALIASES.get(raw_field, _camel_to_snake(raw_field))
        target.append(_make_evidence(field, value, source, f"bookorbit:{locator}.{raw_field}", "bookorbit_snapshot", SOURCE_RANK[source] / 100, sha256))


CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("title", re.compile(r"^\s*(?:书名|書名|作品名|标题|標題|title)\s*[:：]\s*(.{1,240})\s*$", re.I), 0.93),
    ("authors", re.compile(r"^\s*(?:作者|著者|编著|編著|author|written by)\s*[:：]\s*(.{1,240})\s*$", re.I), 0.93),
    ("publisher", re.compile(r"^\s*(?:出版社|出版者|publisher)\s*[:：]\s*(.{1,240})\s*$", re.I), 0.9),
    ("isbn", re.compile(r"^\s*ISBN(?:-1[03])?\s*[:：]?\s*([0-9Xx\-\s]{10,24})\s*$", re.I), 0.98),
)


def extract_content_evidence(text_path: Path, artifact_sha256: str, edge_lines: int = 600) -> list[Evidence]:
    first: list[tuple[int, str]] = []
    tail: deque[tuple[int, str]] = deque(maxlen=edge_lines)
    explicit: list[tuple[int, str]] = []
    self_references: Counter[str] = Counter()
    with text_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\r\n")
            if line_number <= edge_lines:
                first.append((line_number, line))
            else:
                tail.append((line_number, line))
            if len(line) <= 500 and any(pattern.match(line) for _, pattern, _ in CONTENT_PATTERNS):
                explicit.append((line_number, line))
            for match in re.finditer(r"([\u3400-\u9fff]{2,8}(?:主人|先生|女士))", line):
                self_references[match.group(1)] += 1
    indexed = list(dict.fromkeys(first + explicit + list(tail)))
    found: list[Evidence] = []
    for line_number, line in indexed:
        if not line.strip() or len(line) > 500:
            continue
        for field, pattern, confidence in CONTENT_PATTERNS:
            match = pattern.match(line)
            if not match:
                continue
            value = normalize_text(match.group(1))
            warnings: tuple[str, ...] = ()
            canonical_field = field
            if field == "isbn":
                isbn = normalize_isbn(value)
                if isbn is None:
                    warnings = ("invalid_isbn_checksum",)
                else:
                    value = isbn
                    canonical_field = "isbn13" if len(isbn) == 13 else "isbn10"
            elif field == "authors":
                value = [part.strip() for part in re.split(r"\s*(?:、|;|；|/|／)\s*", value) if part.strip()]
            found.append(_make_evidence(
                canonical_field, value, SourceClass.CONTENT, f"text:line:{line_number}",
                "explicit_label", confidence, artifact_sha256, warnings,
            ))
    front_matter = [(number, normalize_text(line)) for number, line in first if line.strip()][:40]
    heuristic_count = 0
    for line_number, value in front_matter:
        if not _looks_like_front_matter_title(value):
            continue
        found.append(_make_evidence(
            "title", value, SourceClass.CONTENT, f"text:line:{line_number}",
            "front_matter_title_candidate", 0.35, artifact_sha256,
            ("heuristic_front_matter_candidate",),
        ))
        heuristic_count += 1
        if heuristic_count == 3:
            break
    front_text = " ".join(value for _, value in front_matter)
    prose_patterns: tuple[tuple[str, re.Pattern[str], float], ...] = (
        ("title", re.compile(r"书名.{0,30}?(?:改成|定为|叫作)\s*《[“”\"']?([^》]{2,100})》"), 0.9),
        ("publisher", re.compile(r"(?:将由|由)\s*([\u3400-\u9fff]{2,24}出版社)\s*(?:出版|在|发)"), 0.85),
    )
    for field, pattern, confidence in prose_patterns:
        match = pattern.search(front_text)
        if match:
            value = normalize_text(match.group(1)).strip("“”\"' ")
            found.append(_make_evidence(
                field, value, SourceClass.CONTENT, "text:front-matter:lines:1-40",
                "front_matter_prose_statement", confidence, artifact_sha256,
            ))
    for name, count in self_references.most_common(3):
        if count < 3:
            continue
        found.append(_make_evidence(
            "authors", [name], SourceClass.CONTENT, "text:whole-document:self-reference",
            "repeated_self_reference", min(0.85, 0.5 + count / 100), artifact_sha256,
            (f"inferred_from_{count}_self_references",),
        ))
    return found


def _looks_like_front_matter_title(value: str) -> bool:
    if not 2 <= len(value) <= 120:
        return False
    lowered = value.casefold()
    if any(marker in lowered for marker in (
        "http://", "https://", "www.", "copyright", "版权所有", "出版社", "制作",
        "校对", "仅供", "声明", "这个系列", "由于", "因此", "出版", "首发",
    )):
        return False
    if value.endswith(("。", "！", "？", ".", "!", "?", ";", "；")):
        return False
    letters = sum(char.isalpha() for char in value)
    punctuation = sum(unicodedata.category(char).startswith("P") for char in value)
    return letters >= 2 and punctuation <= max(3, len(value) // 8)


def extract_section_evidence(sections: Sequence[EbookSection], artifact_sha256: str) -> list[Evidence]:
    found: list[Evidence] = []
    for section in sections:
        if section.index >= 8 and section.hint not in {"title", "copyright", "colophon"}:
            continue
        locator = f"epub:{section.document}#section-{section.index}"
        if section.heading and _looks_like_front_matter_title(section.heading):
            found.append(_make_evidence(
                "title", normalize_text(section.heading), SourceClass.CONTENT, locator,
                "structured_heading_candidate", 0.55 if section.index < 4 else 0.4,
                artifact_sha256, ("heuristic_structured_heading",),
            ))
        for line in section.text.splitlines():
            if len(line) > 500:
                continue
            for field, pattern, confidence in CONTENT_PATTERNS:
                match = pattern.match(line)
                if not match:
                    continue
                value: object = normalize_text(match.group(1))
                canonical_field = field
                warnings: tuple[str, ...] = ()
                if field == "isbn":
                    isbn = normalize_isbn(str(value))
                    if isbn:
                        value = isbn
                        canonical_field = "isbn13" if len(isbn) == 13 else "isbn10"
                    else:
                        warnings = ("invalid_isbn_checksum",)
                elif field == "authors":
                    value = [part.strip() for part in re.split(r"\s*(?:、|;|；|/|／)\s*", str(value)) if part.strip()]
                found.append(_make_evidence(
                    canonical_field, value, SourceClass.CONTENT, locator,
                    "structured_explicit_label", confidence, artifact_sha256, warnings,
                ))
    return found


def _make_evidence(field: str, value: object, source: SourceClass, locator: str, method: str, confidence: float, sha256: str, warnings: Sequence[str] = ()) -> Evidence:
    normalized = normalize_value(field, value)
    identity = json.dumps([EVIDENCE_MODEL_VERSION, field, normalized, source, locator, method, sha256], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    evidence_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
    return Evidence(evidence_id, field, value, normalized, source, SOURCE_RANK[source], locator, method, confidence, sha256, tuple(warnings))


def _deduplicate(evidence: Iterable[Evidence]) -> list[Evidence]:
    unique: dict[tuple[str, str, SourceClass], Evidence] = {}
    for candidate in evidence:
        key = (candidate.field, _json(candidate.normalized_value), candidate.source)
        current = unique.get(key)
        if current is None or candidate.confidence > current.confidence:
            unique[key] = candidate
    return list(unique.values())


def _mark_conflicts(evidence: list[Evidence]) -> tuple[list[Evidence], dict[str, tuple[str, ...]]]:
    by_field: dict[str, dict[str, list[Evidence]]] = {}
    for candidate in evidence:
        by_field.setdefault(candidate.field, {}).setdefault(_json(candidate.normalized_value), []).append(candidate)
    conflicts: dict[str, tuple[str, ...]] = {}
    groups: dict[str, str] = {}
    for field, values in by_field.items():
        if len(values) <= 1 or field in {"identifiers", "genres", "tags"}:
            continue
        group = "conflict-" + hashlib.sha256((field + "|" + "|".join(sorted(values))).encode()).hexdigest()[:16]
        ids = tuple(candidate.evidence_id for candidates in values.values() for candidate in candidates)
        conflicts[group] = ids
        groups.update({evidence_id: group for evidence_id in ids})
    return [replace(candidate, conflict_group=groups.get(candidate.evidence_id)) for candidate in evidence], conflicts


def _camel_to_snake(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


"""MOBI/AZW metadata and text extraction through a sandboxable Calibre process."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from .structured_epub import extract_structured_epub


DC = "{http://purl.org/dc/elements/1.1/}"


class ParserUnavailable(RuntimeError):
    """A required parser binary is unavailable."""


class ParseError(RuntimeError):
    """The parser could not safely extract the artifact."""


@dataclass(frozen=True, slots=True)
class ParsedEbook:
    format: str
    metadata: dict[str, list[str]]
    metadata_path: Path
    text_path: Path
    text_characters: int
    text_lines: int
    replacement_characters: int
    sections_path: Path
    section_count: int
    spine_documents: int

    def manifest(self) -> dict[str, object]:
        return {
            "format": self.format,
            "metadata": self.metadata,
            "metadata_path": str(self.metadata_path),
            "text_path": str(self.text_path),
            "text_characters": self.text_characters,
            "text_lines": self.text_lines,
            "replacement_characters": self.replacement_characters,
            "sections_path": str(self.sections_path),
            "section_count": self.section_count,
            "spine_documents": self.spine_documents,
        }


class CalibreEbookParser:
    supported_formats = frozenset({"mobi", "azw", "azw3"})

    def __init__(self, timeout_seconds: int = 120):
        self.timeout_seconds = timeout_seconds
        self.ebook_meta = shutil.which("ebook-meta")
        self.ebook_convert = shutil.which("ebook-convert")
        if not self.ebook_meta or not self.ebook_convert:
            raise ParserUnavailable("Calibre ebook-meta and ebook-convert are required")

    def parse(self, artifact: Path, format: str, output_root: Path) -> ParsedEbook:
        normalized_format = format.lower().lstrip(".")
        if normalized_format not in self.supported_formats:
            raise ParseError(f"Calibre parser does not support {format}")
        output_root.mkdir(parents=True, exist_ok=True)
        metadata_path = output_root / "metadata.opf"
        text_path = output_root / "content.txt"
        manifest_path = output_root / "manifest.json"
        normalized_epub_path = output_root / "normalized.epub"
        sections_path = output_root / "sections.json"
        with tempfile.TemporaryDirectory(prefix="bookorbit-calibre-") as temporary_name:
            temporary = Path(temporary_name)
            input_path = temporary / f"input.{normalized_format}"
            input_path.symlink_to(artifact.resolve())
            environment = {**os.environ, "CALIBRE_CONFIG_DIRECTORY": str(temporary / "calibre-config")}
            self._run([self.ebook_meta, str(input_path), "--to-opf", str(metadata_path)], environment)
            self._run([self.ebook_convert, str(input_path), str(text_path), "--txt-output-formatting=plain"], environment)
            self._run([self.ebook_convert, str(input_path), str(normalized_epub_path)], environment)
        metadata = parse_opf(metadata_path)
        section_count, spine_documents = extract_structured_epub(normalized_epub_path, sections_path)
        text = text_path.read_text(encoding="utf-8", errors="replace")
        result = ParsedEbook(
            format=normalized_format,
            metadata=metadata,
            metadata_path=metadata_path,
            text_path=text_path,
            text_characters=len(text),
            text_lines=len(text.splitlines()),
            replacement_characters=text.count("\ufffd"),
            sections_path=sections_path,
            section_count=section_count,
            spine_documents=spine_documents,
        )
        manifest_path.write_text(json.dumps(result.manifest(), ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def _run(self, command: list[str], environment: dict[str, str]) -> None:
        try:
            completed = subprocess.run(
                command,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self.timeout_seconds,
                check=False,
                text=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise ParseError(f"Parser timed out after {self.timeout_seconds} seconds") from exc
        if completed.returncode != 0:
            last_line = completed.stdout.strip().splitlines()[-1:] or ["unknown parser error"]
            raise ParseError(f"Calibre failed: {last_line[0][:300]}")


def parse_opf(path: Path) -> dict[str, list[str]]:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ParseError("Calibre produced an invalid OPF document") from exc
    result: dict[str, list[str]] = {}
    for field in ("title", "creator", "language", "publisher", "identifier", "date", "description", "subject"):
        values = ["".join(element.itertext()).strip() for element in root.findall(f".//{DC}{field}")]
        values = [value for value in values if value]
        if values:
            result[field] = values
    return result


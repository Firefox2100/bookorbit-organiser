"""Host-side scanned-PDF planning and isolated PaddleOCR execution."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Iterable

OCR_ENGINE_VERSION = "3.2.1"
OCR_MODEL_VERSION = "paddleocr-3.x-default-ch"


@dataclass(frozen=True, slots=True)
class PreparedOcrDocument:
    item_id: int
    artifact_id: int
    artifact_sha256: str
    page_count: int
    pages: tuple[int, ...]
    output_dir: Path
    ocr_id: int


def pdf_page_count(path: Path) -> int:
    completed = subprocess.run(
        ["pdfinfo", str(path)], check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    match = re.search(r"^Pages:\s+(\d+)\s*$", completed.stdout, re.MULTILINE)
    if not match:
        raise RuntimeError("pdfinfo did not report a page count")
    return int(match.group(1))


def is_scanned_pdf(path: Path, sample_pages: int = 10) -> bool:
    text = subprocess.run(
        ["pdftotext", "-f", "1", "-l", str(sample_pages), str(path), "-"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ).stdout.decode("utf-8", "replace")
    return len("".join(text.split())) < 100


def metadata_pages(page_count: int) -> tuple[int, ...]:
    pages = set(range(1, min(page_count, 12) + 1))
    pages.update(range(max(1, page_count - 2), page_count + 1))
    return tuple(sorted(pages))


def render_pages(pdf_path: Path, output_dir: Path, pages: Iterable[int]) -> list[Path]:
    page_dir = output_dir / "pages"
    page_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    for page in pages:
        target = page_dir / f"page-{page:05d}"
        image = target.with_suffix(".png")
        if not image.exists():
            subprocess.run([
                "pdftoppm", "-f", str(page), "-l", str(page), "-singlefile",
                "-png", "-r", "230", str(pdf_path), str(target),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        rendered.append(image)
    return rendered


def write_manifest(documents: Iterable[PreparedOcrDocument], workspace: Path) -> Path:
    manifest_path = workspace / "data" / "ocr" / "batch-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "documents": [{
            "item_id": document.item_id,
            "ocr_id": document.ocr_id,
            "output_dir": str(document.output_dir.relative_to(workspace)),
            "pages": [{
                "number": page,
                "image": str((document.output_dir / "pages" / f"page-{page:05d}.png").relative_to(workspace)),
            } for page in document.pages],
        } for document in documents],
    }
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path


def run_paddle_container(*, image: str, device: str, workspace: Path, manifest: Path) -> None:
    command = ["docker", "run", "--rm"]
    if device.startswith("gpu:"):
        gpu = device.split(":", 1)[1]
        if not gpu.isdigit():
            raise ValueError("BOOKORBIT_OCR_DEVICE must be cpu or gpu:N")
        command.extend(["--gpus", f"device={gpu}"])
        command.extend(["-e", "BOOKORBIT_OCR_USE_GPU=1"])
    elif device != "cpu":
        raise ValueError("BOOKORBIT_OCR_DEVICE must be cpu or gpu:N")
    command.extend([
        "-e", "PADDLE_PDX_MODEL_SOURCE=HUGGINGFACE",
        "-v", f"{workspace}:/workspace",
        "-v", "bookorbit-paddle-models:/root/.paddlex",
        image, "/workspace/" + str(manifest.relative_to(workspace)),
    ])
    subprocess.run(command, check=True, cwd=workspace)


def load_worker_result(document: PreparedOcrDocument) -> tuple[Path, Path, int]:
    result_path = document.output_dir / "result.json"
    text_path = document.output_dir / "content.txt"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "complete" or not text_path.is_file():
        raise RuntimeError(str(result.get("error") or "PaddleOCR worker did not complete"))
    text = text_path.read_text(encoding="utf-8")
    return text_path, result_path, len(text)


def write_ocr_sections(result_path: Path, sections_path: Path) -> int:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    sections: list[dict[str, object]] = []
    for page in result.get("pages", []):
        if not isinstance(page, dict) or not isinstance(page.get("number"), int):
            continue
        lines = page.get("lines")
        text = "\n".join(line for line in lines if isinstance(line, str)).strip() if isinstance(lines, list) else ""
        if text:
            sections.append({
                "index": len(sections), "document": f"page-{page['number']}",
                "heading": None, "text": text,
                "hint": "front_matter" if page["number"] <= 12 else "colophon",
            })
    sections_path.write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(sections)

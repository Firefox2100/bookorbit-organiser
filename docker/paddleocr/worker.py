"""PaddleOCR container entry point; input and output stay in the mounted workspace."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback

from paddleocr import PaddleOCR


def result_payload(result) -> dict:
    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, dict):
        return value
    value = getattr(result, "res", None)
    if isinstance(value, dict):
        return value
    return {"representation": str(result)}


def texts_from(payload: object) -> list[str]:
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"rec_texts", "texts"} and isinstance(value, list):
                found.extend(item for item in value if isinstance(item, str))
            else:
                found.extend(texts_from(value))
    elif isinstance(payload, list):
        for value in payload:
            found.extend(texts_from(value))
    return found


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: worker.py /workspace/path/to/manifest.json")
    manifest_path = Path(sys.argv[1])
    workspace = Path("/workspace")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ocr = PaddleOCR(
        lang="ch",
        device="gpu:0" if os.getenv("BOOKORBIT_OCR_USE_GPU") == "1" else "cpu",
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )
    failed = False
    for document in manifest["documents"]:
        output_dir = workspace / document["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)
        pages = []
        combined: list[str] = []
        try:
            for page in document["pages"]:
                predictions = list(ocr.predict(str(workspace / page["image"])))
                payloads = [result_payload(prediction) for prediction in predictions]
                lines = []
                for payload in payloads:
                    lines.extend(texts_from(payload))
                pages.append({"number": page["number"], "lines": lines, "raw": payloads})
                combined.append(f"\n\n--- page {page['number']} ---\n\n" + "\n".join(lines))
            (output_dir / "content.txt").write_text("".join(combined).lstrip(), encoding="utf-8")
            result = {"status": "complete", "pages": pages}
        except Exception as exc:
            failed = True
            result = {"status": "error", "error": str(exc), "traceback": traceback.format_exc()[-4000:]}
        temporary = output_dir / "result.tmp"
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(output_dir / "result.json")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

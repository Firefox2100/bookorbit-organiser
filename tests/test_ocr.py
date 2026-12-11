from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from bookorbit_organiser.ocr import PreparedOcrDocument, metadata_pages, write_manifest, write_ocr_sections


class OcrTests(unittest.TestCase):
    def test_metadata_pages_select_front_and_back_without_duplicates(self) -> None:
        self.assertEqual(metadata_pages(5), (1, 2, 3, 4, 5))
        self.assertEqual(metadata_pages(20), (*range(1, 13), 18, 19, 20))

    def test_manifest_uses_workspace_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output = workspace / "data" / "ocr" / "hash"
            document = PreparedOcrDocument(7, 3, "hash", 20, (1, 20), output, 9)
            manifest = write_manifest([document], workspace)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["documents"][0]["output_dir"], "data/ocr/hash")
            self.assertEqual(payload["documents"][0]["pages"][1]["image"], "data/ocr/hash/pages/page-00020.png")

    def test_worker_result_becomes_page_sections(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / "result.json"
            result.write_text(json.dumps({
                "status": "complete",
                "pages": [{"number": 1, "lines": ["Synthetic title", "Synthetic author"]}],
            }), encoding="utf-8")
            sections = root / "sections.json"
            count = write_ocr_sections(result, sections)
            payload = json.loads(sections.read_text(encoding="utf-8"))
            self.assertEqual(count, 1)
            self.assertEqual(payload[0]["document"], "page-1")
            self.assertIn("Synthetic author", payload[0]["text"])


if __name__ == "__main__":
    unittest.main()

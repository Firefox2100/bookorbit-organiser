from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from bookorbit_organiser.parsers.calibre import parse_opf


class OpfParsingTests(unittest.TestCase):
    def test_extracts_synthetic_metadata_without_book_content(self) -> None:
        document = '''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:title>Synthetic title</dc:title><dc:creator>Synthetic author</dc:creator>
<dc:language>zho</dc:language><dc:identifier>urn:synthetic:1</dc:identifier>
</metadata></package>'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.opf"
            path.write_text(document, encoding="utf-8")
            result = parse_opf(path)
        self.assertEqual(result["title"], ["Synthetic title"])
        self.assertEqual(result["language"], ["zho"])


if __name__ == "__main__":
    unittest.main()

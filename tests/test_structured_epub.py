from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from bookorbit_organiser.evidence import EvidenceBundle
from bookorbit_organiser.llm_packet import MAX_PASSAGE_CHARACTERS, build_llm_packet, write_packet
from bookorbit_organiser.parsers.structured_epub import extract_structured_epub, load_sections


class StructuredEpubTests(unittest.TestCase):
    def test_extracts_spine_headings_and_builds_bounded_packet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            epub = root / "synthetic.epub"
            with ZipFile(epub, "w") as archive:
                archive.writestr("mimetype", "application/epub+zip")
                archive.writestr("META-INF/container.xml", '''
<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>''')
                archive.writestr("OEBPS/content.opf", '''
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <manifest><item id="front" href="front.xhtml" media-type="application/xhtml+xml"/></manifest>
  <spine><itemref idref="front"/></spine>
</package>''')
                archive.writestr("OEBPS/front.xhtml", '''
<html xmlns="http://www.w3.org/1999/xhtml"><body>
  <h1>Synthetic Title</h1><p>作者：Synthetic Writer</p>
  <h2>Copyright</h2><p>ISBN: 978-0-306-40615-7</p>
</body></html>''')
            sections_path = root / "sections.json"
            section_count, documents = extract_structured_epub(epub, sections_path)
            sections = load_sections(sections_path)
            self.assertEqual(documents, 1)
            self.assertEqual(section_count, 2)
            self.assertEqual(sections[0].heading, "Synthetic Title")
            self.assertEqual(sections[1].hint, "copyright")

            bundle = EvidenceBundle("1", 1, "a" * 64, (), {})
            packet = build_llm_packet(bundle, sections_path)
            self.assertEqual(len(packet.passages), 2)
            self.assertTrue(all(len(passage.text) <= MAX_PASSAGE_CHARACTERS for passage in packet.passages))
            packet_path = root / "packet.json"
            digest, byte_count = write_packet(packet, packet_path)
            self.assertEqual(len(digest), 64)
            self.assertEqual(byte_count, packet_path.stat().st_size)


if __name__ == "__main__":
    unittest.main()

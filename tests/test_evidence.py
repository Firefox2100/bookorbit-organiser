from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from bookorbit_organiser.evidence import (
    SourceClass,
    build_evidence_bundle,
    normalize_isbn,
    normalize_language,
)


class EvidenceTests(unittest.TestCase):
    def test_normalizes_language_and_validates_isbn(self) -> None:
        self.assertEqual(normalize_language("zho"), "zh")
        self.assertEqual(normalize_isbn("978-0-306-40615-7"), "9780306406157")
        self.assertIsNone(normalize_isbn("978-0-306-40615-8"))

    def test_builds_provenance_and_marks_conflicting_titles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            text_path = Path(directory) / "content.txt"
            text_path.write_text(
                "书名：Synthetic Content Title\n作者：Synthetic Writer\nISBN: 978-0-306-40615-7\n",
                encoding="utf-8",
            )
            bundle = build_evidence_bundle(
                item_id=1,
                artifact_sha256="a" * 64,
                artifact_format="mobi",
                artifact_size=100,
                dock_item={
                    "embeddedMetadata": {"title": "Reported Title", "authors": ["Reported Writer"]},
                    "selectedMetadata": None,
                    "fetchedMetadata": {"title": "Fetched Title"},
                },
                manifest={
                    "metadata": {"title": ["Embedded Title"], "creator": ["Embedded Writer"], "language": ["zho"]},
                    "text_characters": 80,
                    "text_lines": 3,
                    "replacement_characters": 0,
                },
                text_path=text_path,
            )

        content_title = next(item for item in bundle.evidence if item.field == "title" and item.source == SourceClass.CONTENT)
        self.assertEqual(content_title.value, "Synthetic Content Title")
        self.assertIsNotNone(content_title.conflict_group)
        self.assertTrue(any(item.field == "isbn13" for item in bundle.evidence))
        self.assertGreater(len(bundle.conflicts), 0)

    def test_front_matter_candidates_are_explicitly_low_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "content.txt"
            path.write_text("Synthetic Standalone Title\n\nThis is a sentence and should not win.\n", encoding="utf-8")
            bundle = build_evidence_bundle(
                item_id=2, artifact_sha256="c" * 64, artifact_format="mobi", artifact_size=10,
                dock_item={}, manifest={"metadata": {}}, text_path=path,
            )
        candidate = next(item for item in bundle.evidence if item.method == "front_matter_title_candidate")
        self.assertEqual(candidate.confidence, 0.35)
        self.assertIn("heuristic_front_matter_candidate", candidate.warnings)

    def test_stable_ids_for_identical_inputs(self) -> None:
        kwargs = dict(
            item_id=1, artifact_sha256="b" * 64, artifact_format="mobi", artifact_size=100,
            dock_item={}, manifest={"metadata": {}},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "content.txt"
            path.write_text("Title: Synthetic\n", encoding="utf-8")
            first = build_evidence_bundle(text_path=path, **kwargs)
            second = build_evidence_bundle(text_path=path, **kwargs)
        self.assertEqual([item.evidence_id for item in first.evidence], [item.evidence_id for item in second.evidence])

    def test_extracts_prose_title_publisher_and_repeated_self_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "content.txt"
            path.write_text(
                "这本文章将由合成示例出版社出版。\n"
                "同出版方商量后，书名改成《合成书名》。\n"
                "合成主人以为如此。\n合成主人再次说明。\n合成主人最后总结。\n",
                encoding="utf-8",
            )
            bundle = build_evidence_bundle(
                item_id=3, artifact_sha256="d" * 64, artifact_format="mobi", artifact_size=10,
                dock_item={}, manifest={"metadata": {}}, text_path=path,
            )
        methods = {(item.field, item.method) for item in bundle.evidence}
        self.assertIn(("title", "front_matter_prose_statement"), methods)
        self.assertIn(("publisher", "front_matter_prose_statement"), methods)
        self.assertIn(("authors", "repeated_self_reference"), methods)


if __name__ == "__main__":
    unittest.main()

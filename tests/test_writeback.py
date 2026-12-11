from __future__ import annotations

import unittest

from bookorbit_organiser.writeback import metadata_diff, remote_fingerprint, verify_metadata, writeback_payload


class WritebackTests(unittest.TestCase):
    def test_payload_omits_nulls_and_unrecognized_fields(self) -> None:
        payload = writeback_payload({"metadata": {
            "title": "Synthetic", "authors": ["Example"], "subtitle": None,
            "seriesIndex": 2.5, "unknown": "ignored",
        }})
        self.assertEqual(payload, {
            "title": "Synthetic", "authors": ["Example"], "seriesIndex": "2.5",
        })

    def test_diff_and_verification_cover_only_proposed_fields(self) -> None:
        proposed = {"title": "New", "authors": ["Example"]}
        diff = metadata_diff({"title": "Old", "authors": ["Example"], "tags": ["keep"]}, proposed)
        self.assertEqual(diff, {"title": {"before": "Old", "after": "New"}})
        self.assertEqual(verify_metadata({"selectedMetadata": {**proposed, "tags": ["keep"]}}, proposed), [])

    def test_remote_fingerprint_changes_with_metadata(self) -> None:
        first = {"id": 1, "updatedAt": "x", "selectedMetadata": {"title": "One"}}
        second = {"id": 1, "updatedAt": "x", "selectedMetadata": {"title": "Two"}}
        self.assertNotEqual(remote_fingerprint(first), remote_fingerprint(second))


if __name__ == "__main__":
    unittest.main()

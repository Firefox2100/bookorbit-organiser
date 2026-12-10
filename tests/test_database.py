from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from bookorbit_organiser.database import Database


class DatabaseTests(unittest.TestCase):
    def test_page_upsert_is_idempotent_and_partial_sync_does_not_mark_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "state.sqlite3")
            database.migrate()
            first = database.begin_sync()
            database.store_page(first, [{
                "id": 42,
                "fileName": "synthetic.epub",
                "status": "ready",
                "format": "epub",
                "fileSize": 123,
                "createdAt": "2024-01-01T00:00:00Z",
                "updatedAt": "2024-01-01T00:00:00Z",
            }])
            database.complete_sync(first, full_scan=True)

            second = database.begin_sync()
            database.store_page(second, [{
                "id": 42,
                "fileName": "renamed-synthetic.epub",
                "status": "ready",
                "format": "epub",
                "fileSize": 124,
            }])
            database.complete_sync(second, full_scan=False)

            connection = sqlite3.connect(database.path)
            try:
                row = connection.execute(
                    "SELECT COUNT(*), file_name, file_size, present FROM dock_items WHERE bookorbit_id=42"
                ).fetchone()
            finally:
                connection.close()
            self.assertEqual(row, (1, "renamed-synthetic.epub", 124, 1))


if __name__ == "__main__":
    unittest.main()


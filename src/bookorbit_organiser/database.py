"""SQLite persistence for paginated discovery."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterable, Iterator, Mapping
import uuid


SCHEMA_VERSION = 1


class Database:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def migrate(self) -> None:
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sync_runs (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    successful INTEGER NOT NULL DEFAULT 0,
                    pages INTEGER NOT NULL DEFAULT 0,
                    items INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS dock_items (
                    bookorbit_id INTEGER PRIMARY KEY,
                    status TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    format TEXT,
                    file_size INTEGER,
                    remote_created_at TEXT,
                    remote_updated_at TEXT,
                    raw_json TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    last_sync_run_id TEXT NOT NULL REFERENCES sync_runs(id),
                    present INTEGER NOT NULL DEFAULT 1,
                    lifecycle_state TEXT NOT NULL DEFAULT 'discovered'
                );
                CREATE INDEX IF NOT EXISTS dock_items_status_idx ON dock_items(status, present);
                CREATE INDEX IF NOT EXISTS dock_items_updated_idx ON dock_items(remote_updated_at);
                CREATE TABLE IF NOT EXISTS artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bookorbit_id INTEGER NOT NULL REFERENCES dock_items(bookorbit_id),
                    file_name TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    role TEXT NOT NULL,
                    format TEXT,
                    expected_size INTEGER,
                    actual_size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    cache_path TEXT NOT NULL,
                    remote_etag TEXT,
                    acquired_at TEXT NOT NULL,
                    UNIQUE(bookorbit_id, file_name, sha256)
                );
                CREATE INDEX IF NOT EXISTS artifacts_hash_idx ON artifacts(sha256);
                CREATE TABLE IF NOT EXISTS extracted_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    parser TEXT NOT NULL,
                    parser_version TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    text_path TEXT NOT NULL,
                    text_characters INTEGER NOT NULL,
                    text_lines INTEGER NOT NULL,
                    replacement_characters INTEGER NOT NULL,
                    extracted_at TEXT NOT NULL,
                    UNIQUE(artifact_id, parser, parser_version)
                );
            """)
            row = db.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            if row is None:
                db.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
            elif row["version"] != SCHEMA_VERSION:
                raise RuntimeError(f"Unsupported database schema version {row['version']}")

    def begin_sync(self) -> str:
        run_id = str(uuid.uuid4())
        with self.connect() as db:
            db.execute("INSERT INTO sync_runs(id, started_at) VALUES (?, ?)", (run_id, _now()))
        return run_id

    def store_page(self, run_id: str, items: Iterable[Mapping[str, object]]) -> int:
        now = _now()
        count = 0
        with self.connect() as db:
            for item in items:
                item_id = item.get("id")
                file_name = item.get("fileName")
                status = item.get("status")
                if not isinstance(item_id, int) or not isinstance(file_name, str) or not isinstance(status, str):
                    raise ValueError("Dock item lacks id, fileName, or status")
                db.execute("""
                    INSERT INTO dock_items(
                        bookorbit_id, status, file_name, format, file_size,
                        remote_created_at, remote_updated_at, raw_json,
                        first_seen_at, last_seen_at, last_sync_run_id, present
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(bookorbit_id) DO UPDATE SET
                        status=excluded.status, file_name=excluded.file_name,
                        format=excluded.format, file_size=excluded.file_size,
                        remote_created_at=excluded.remote_created_at,
                        remote_updated_at=excluded.remote_updated_at,
                        raw_json=excluded.raw_json, last_seen_at=excluded.last_seen_at,
                        last_sync_run_id=excluded.last_sync_run_id, present=1
                """, (
                    item_id, status, file_name, item.get("format"), item.get("fileSize"),
                    item.get("createdAt"), item.get("updatedAt"),
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")),
                    now, now, run_id,
                ))
                count += 1
            db.execute("UPDATE sync_runs SET pages=pages+1, items=items+? WHERE id=?", (count, run_id))
        return count

    def complete_sync(self, run_id: str, *, full_scan: bool) -> None:
        with self.connect() as db:
            if full_scan:
                db.execute("UPDATE dock_items SET present=0 WHERE last_sync_run_id <> ?", (run_id,))
            db.execute("UPDATE sync_runs SET completed_at=?, successful=1 WHERE id=?", (_now(), run_id))

    def record_artifact(self, artifact) -> None:
        with self.connect() as db:
            db.execute("""
                INSERT INTO artifacts(
                    bookorbit_id, file_name, relative_path, role, format,
                    expected_size, actual_size, sha256, cache_path, remote_etag, acquired_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bookorbit_id, file_name, sha256) DO UPDATE SET
                    relative_path=excluded.relative_path, actual_size=excluded.actual_size,
                    cache_path=excluded.cache_path, remote_etag=excluded.remote_etag,
                    acquired_at=excluded.acquired_at
            """, (
                artifact.resolved.item_id, artifact.resolved.file_name,
                artifact.resolved.relative_path, artifact.resolved.role,
                artifact.resolved.format, artifact.resolved.expected_size,
                artifact.size, artifact.sha256, str(artifact.path),
                artifact.resolved.remote.etag, _now(),
            ))

    def latest_artifact(self, item_id: int) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("""
                SELECT id, bookorbit_id, format, sha256, cache_path, actual_size
                FROM artifacts WHERE bookorbit_id=? ORDER BY acquired_at DESC, id DESC LIMIT 1
            """, (item_id,)).fetchone()

    def record_extracted_document(self, artifact_id: int, parsed, parser_version: str = "1") -> None:
        with self.connect() as db:
            db.execute("""
                INSERT INTO extracted_documents(
                    artifact_id, parser, parser_version, manifest_json, text_path,
                    text_characters, text_lines, replacement_characters, extracted_at
                ) VALUES (?, 'calibre', ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id, parser, parser_version) DO UPDATE SET
                    manifest_json=excluded.manifest_json, text_path=excluded.text_path,
                    text_characters=excluded.text_characters, text_lines=excluded.text_lines,
                    replacement_characters=excluded.replacement_characters,
                    extracted_at=excluded.extracted_at
            """, (
                artifact_id, parser_version,
                json.dumps(parsed.manifest(), ensure_ascii=False, separators=(",", ":")),
                str(parsed.text_path), parsed.text_characters, parsed.text_lines,
                parsed.replacement_characters, _now(),
            ))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


"""SQLite persistence for paginated discovery."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterable, Iterator, Mapping
import uuid


SCHEMA_VERSION = 5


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
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    model_version TEXT NOT NULL,
                    field TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    normalized_json TEXT NOT NULL,
                    source_class TEXT NOT NULL,
                    source_rank INTEGER NOT NULL,
                    locator TEXT NOT NULL,
                    method TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    warnings_json TEXT NOT NULL,
                    conflict_group TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS evidence_artifact_field_idx ON evidence(artifact_id, field);
                CREATE INDEX IF NOT EXISTS evidence_conflict_idx ON evidence(conflict_group);
                CREATE TABLE IF NOT EXISTS llm_packets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    packet_version TEXT NOT NULL,
                    packet_sha256 TEXT NOT NULL,
                    packet_path TEXT NOT NULL,
                    byte_count INTEGER NOT NULL,
                    passage_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(artifact_id, packet_version, packet_sha256)
                );
                CREATE TABLE IF NOT EXISTS llm_runs (
                    id TEXT PRIMARY KEY,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    packet_sha256 TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    usage_json TEXT,
                    response_metadata_json TEXT,
                    error_message TEXT
                );
                CREATE TABLE IF NOT EXISTS proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    llm_run_id TEXT NOT NULL UNIQUE REFERENCES llm_runs(id),
                    proposal_json TEXT NOT NULL,
                    needs_human_review INTEGER NOT NULL,
                    validation_errors_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metadata_search_runs (
                    id TEXT PRIMARY KEY,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    llm_run_id TEXT REFERENCES llm_runs(id),
                    query_json TEXT NOT NULL,
                    providers_json TEXT NOT NULL,
                    fresh INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    provider_outcomes_json TEXT,
                    error_message TEXT
                );
                CREATE TABLE IF NOT EXISTS metadata_search_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    search_run_id TEXT NOT NULL REFERENCES metadata_search_runs(id),
                    provider TEXT NOT NULL,
                    provider_record_id TEXT,
                    candidate_json TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(search_run_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS metadata_candidates_run_provider_idx
                    ON metadata_search_candidates(search_run_id, provider);
                CREATE TABLE IF NOT EXISTS metadata_reconciliation_runs (
                    id TEXT PRIMARY KEY,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    llm_run_id TEXT NOT NULL REFERENCES llm_runs(id),
                    search_run_id TEXT NOT NULL REFERENCES metadata_search_runs(id),
                    prompt_version TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    proposal_json TEXT,
                    validation_errors_json TEXT,
                    usage_json TEXT,
                    response_metadata_json TEXT,
                    error_message TEXT
                );
                CREATE TABLE IF NOT EXISTS reconciliation_approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reconciliation_run_id TEXT NOT NULL UNIQUE REFERENCES metadata_reconciliation_runs(id),
                    approved_by TEXT NOT NULL,
                    approved_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metadata_writebacks (
                    id TEXT PRIMARY KEY,
                    bookorbit_id INTEGER NOT NULL REFERENCES dock_items(bookorbit_id),
                    reconciliation_run_id TEXT NOT NULL REFERENCES metadata_reconciliation_runs(id),
                    status TEXT NOT NULL,
                    remote_fingerprint TEXT NOT NULL,
                    remote_before_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    diff_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    applied_at TEXT,
                    remote_after_json TEXT,
                    verification_errors_json TEXT,
                    error_message TEXT
                );
                CREATE TABLE IF NOT EXISTS ocr_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
                    engine TEXT NOT NULL,
                    engine_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    processed_pages_json TEXT NOT NULL,
                    text_path TEXT,
                    result_path TEXT,
                    text_characters INTEGER,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    error_message TEXT,
                    UNIQUE(artifact_id, engine, engine_version, model_version)
                );
            """)
            row = db.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            if row is None:
                db.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
            elif row["version"] in {1, 2, 3, 4}:
                db.execute("UPDATE schema_version SET version=?", (SCHEMA_VERSION,))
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

    def evidence_context(self, item_id: int) -> dict[str, object] | None:
        with self.connect() as db:
            row = db.execute("""
                SELECT a.id AS artifact_id, a.sha256, a.format, a.actual_size,
                       d.raw_json, e.manifest_json, e.text_path
                FROM artifacts a
                JOIN dock_items d ON d.bookorbit_id=a.bookorbit_id
                JOIN extracted_documents e ON e.artifact_id=a.id
                WHERE a.bookorbit_id=?
                ORDER BY e.extracted_at DESC, e.id DESC LIMIT 1
            """, (item_id,)).fetchone()
        if row is None:
            return None
        return {
            "artifact_id": row["artifact_id"], "sha256": row["sha256"],
            "format": row["format"], "actual_size": row["actual_size"],
            "dock_item": json.loads(row["raw_json"]),
            "manifest": json.loads(row["manifest_json"]),
            "text_path": row["text_path"],
        }

    def record_evidence_bundle(self, artifact_id: int, bundle) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM evidence WHERE artifact_id=? AND model_version=?", (artifact_id, bundle.model_version))
            db.executemany("""
                INSERT INTO evidence(
                    evidence_id, artifact_id, model_version, field, value_json,
                    normalized_json, source_class, source_rank, locator, method,
                    confidence, warnings_json, conflict_group, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [(
                candidate.evidence_id, artifact_id, bundle.model_version, candidate.field,
                json.dumps(candidate.value, ensure_ascii=False, separators=(",", ":")),
                json.dumps(candidate.normalized_value, ensure_ascii=False, separators=(",", ":")),
                str(candidate.source), candidate.source_rank, candidate.locator,
                candidate.method, candidate.confidence,
                json.dumps(candidate.warnings, ensure_ascii=False), candidate.conflict_group, _now(),
            ) for candidate in bundle.evidence])

    def record_llm_packet(self, artifact_id: int, packet, packet_path: Path, packet_sha256: str, byte_count: int) -> None:
        with self.connect() as db:
            db.execute("""
                INSERT INTO llm_packets(
                    artifact_id, packet_version, packet_sha256, packet_path,
                    byte_count, passage_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id, packet_version, packet_sha256) DO UPDATE SET
                    packet_path=excluded.packet_path, byte_count=excluded.byte_count,
                    passage_count=excluded.passage_count, created_at=excluded.created_at
            """, (
                artifact_id, packet.packet_version, packet_sha256, str(packet_path),
                byte_count, len(packet.passages), _now(),
            ))

    def latest_llm_packet(self, item_id: int) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("""
                SELECT p.artifact_id, p.packet_sha256, p.packet_path, p.packet_version
                FROM llm_packets p
                JOIN artifacts a ON a.id=p.artifact_id
                WHERE a.bookorbit_id=?
                ORDER BY p.created_at DESC, p.id DESC LIMIT 1
            """, (item_id,)).fetchone()

    def begin_llm_run(self, *, artifact_id: int, packet_sha256: str, prompt_version: str, provider: str, model: str) -> str:
        run_id = str(uuid.uuid4())
        with self.connect() as db:
            db.execute("""
                INSERT INTO llm_runs(
                    id, artifact_id, packet_sha256, prompt_version, provider,
                    model, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
            """, (run_id, artifact_id, packet_sha256, prompt_version, provider, model, _now()))
        return run_id

    def fail_llm_run(self, run_id: str, error_message: str) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE llm_runs SET status='error', completed_at=?, error_message=? WHERE id=?
            """, (_now(), error_message[:2000], run_id))

    def complete_llm_run(self, run_id: str, result, validation_errors: list[str]) -> None:
        proposal_json = result.proposal.model_dump_json()
        with self.connect() as db:
            db.execute("""
                UPDATE llm_runs SET status=?, completed_at=?, usage_json=?,
                    response_metadata_json=? WHERE id=?
            """, (
                "invalid" if validation_errors else "complete", _now(),
                json.dumps(result.usage, separators=(",", ":")),
                json.dumps(result.response_metadata, ensure_ascii=False, separators=(",", ":")),
                run_id,
            ))
            db.execute("""
                INSERT INTO proposals(
                    llm_run_id, proposal_json, needs_human_review,
                    validation_errors_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                run_id, proposal_json,
                int(result.proposal.needs_human_review or bool(validation_errors)),
                json.dumps(validation_errors, ensure_ascii=False), _now(),
            ))

    def latest_valid_proposal(self, item_id: int) -> dict[str, object] | None:
        with self.connect() as db:
            row = db.execute("""
                SELECT a.id AS artifact_id, a.format, r.id AS llm_run_id, p.proposal_json
                FROM proposals p
                JOIN llm_runs r ON r.id=p.llm_run_id
                JOIN artifacts a ON a.id=r.artifact_id
                WHERE a.bookorbit_id=? AND r.status='complete'
                ORDER BY r.completed_at DESC, p.id DESC LIMIT 1
            """, (item_id,)).fetchone()
        if row is None:
            return None
        return {
            "artifact_id": row["artifact_id"],
            "format": row["format"],
            "llm_run_id": row["llm_run_id"],
            "proposal": json.loads(row["proposal_json"]),
        }

    def begin_metadata_search(
        self, *, artifact_id: int, llm_run_id: str | None, query: Mapping[str, object],
        providers: Iterable[str], fresh: bool,
    ) -> str:
        run_id = str(uuid.uuid4())
        with self.connect() as db:
            db.execute("""
                INSERT INTO metadata_search_runs(
                    id, artifact_id, llm_run_id, query_json, providers_json,
                    fresh, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
            """, (
                run_id, artifact_id, llm_run_id,
                json.dumps(query, ensure_ascii=False, separators=(",", ":")),
                json.dumps(list(providers), ensure_ascii=False, separators=(",", ":")),
                int(fresh), _now(),
            ))
        return run_id

    def complete_metadata_search(
        self, run_id: str, candidates: Iterable[Mapping[str, object]], provider_outcomes: Mapping[str, str],
    ) -> int:
        candidate_list = list(candidates)
        with self.connect() as db:
            db.executemany("""
                INSERT INTO metadata_search_candidates(
                    search_run_id, provider, provider_record_id,
                    candidate_json, ordinal, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, [(
                run_id, str(candidate.get("provider")),
                str(candidate["id"]) if candidate.get("id") is not None else None,
                json.dumps(candidate, ensure_ascii=False, separators=(",", ":")),
                ordinal, _now(),
            ) for ordinal, candidate in enumerate(candidate_list)])
            db.execute("""
                UPDATE metadata_search_runs SET status='complete', completed_at=?,
                    provider_outcomes_json=? WHERE id=?
            """, (
                _now(), json.dumps(provider_outcomes, ensure_ascii=False, separators=(",", ":")), run_id,
            ))
        return len(candidate_list)

    def fail_metadata_search(self, run_id: str, error_message: str) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE metadata_search_runs SET status='error', completed_at=?, error_message=? WHERE id=?
            """, (_now(), error_message[:2000], run_id))

    def latest_metadata_search(self, item_id: int) -> dict[str, object] | None:
        with self.connect() as db:
            run = db.execute("""
                SELECT s.id, s.artifact_id, s.llm_run_id, s.query_json
                FROM metadata_search_runs s
                JOIN artifacts a ON a.id=s.artifact_id
                WHERE a.bookorbit_id=? AND s.status='complete'
                ORDER BY s.completed_at DESC LIMIT 1
            """, (item_id,)).fetchone()
            if run is None:
                return None
            candidates = db.execute("""
                SELECT candidate_json FROM metadata_search_candidates
                WHERE search_run_id=? ORDER BY ordinal
            """, (run["id"],)).fetchall()
            proposal = db.execute("""
                SELECT proposal_json FROM proposals WHERE llm_run_id=?
            """, (run["llm_run_id"],)).fetchone()
        if proposal is None:
            return None
        return {
            "search_run_id": run["id"], "artifact_id": run["artifact_id"],
            "llm_run_id": run["llm_run_id"], "query": json.loads(run["query_json"]),
            "local_proposal": json.loads(proposal["proposal_json"]),
            "candidates": [json.loads(row["candidate_json"]) for row in candidates],
        }

    def begin_reconciliation(
        self, *, artifact_id: int, llm_run_id: str, search_run_id: str,
        prompt_version: str, model: str,
    ) -> str:
        run_id = str(uuid.uuid4())
        with self.connect() as db:
            db.execute("""
                INSERT INTO metadata_reconciliation_runs(
                    id, artifact_id, llm_run_id, search_run_id, prompt_version,
                    model, status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)
            """, (run_id, artifact_id, llm_run_id, search_run_id, prompt_version, model, _now()))
        return run_id

    def complete_reconciliation(self, run_id: str, result) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE metadata_reconciliation_runs SET status=?, completed_at=?,
                    proposal_json=?, validation_errors_json=?, usage_json=?,
                    response_metadata_json=? WHERE id=?
            """, (
                result.status, _now(), result.proposal.model_dump_json(),
                json.dumps(result.validation_errors, ensure_ascii=False),
                json.dumps(result.usage, ensure_ascii=False, separators=(",", ":")),
                json.dumps(result.response_metadata, ensure_ascii=False, separators=(",", ":")),
                run_id,
            ))

    def fail_reconciliation(self, run_id: str, error_message: str) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE metadata_reconciliation_runs SET status='error', completed_at=?, error_message=? WHERE id=?
            """, (_now(), error_message[:2000], run_id))

    def latest_reconciliation(self, item_id: int) -> dict[str, object] | None:
        with self.connect() as db:
            row = db.execute("""
                SELECT r.id, r.artifact_id, r.status, r.proposal_json,
                       r.validation_errors_json, a.approved_at
                FROM metadata_reconciliation_runs r
                JOIN artifacts f ON f.id=r.artifact_id
                LEFT JOIN reconciliation_approvals a ON a.reconciliation_run_id=r.id
                WHERE f.bookorbit_id=? AND r.status IN ('ready', 'review', 'no_match')
                ORDER BY r.completed_at DESC LIMIT 1
            """, (item_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"], "artifact_id": row["artifact_id"], "status": row["status"],
            "proposal": json.loads(row["proposal_json"]),
            "validation_errors": json.loads(row["validation_errors_json"] or "[]"),
            "approved_at": row["approved_at"],
        }

    def approve_reconciliation(self, run_id: str, approved_by: str = "local-user") -> None:
        with self.connect() as db:
            db.execute("""
                INSERT INTO reconciliation_approvals(reconciliation_run_id, approved_by, approved_at)
                VALUES (?, ?, ?)
                ON CONFLICT(reconciliation_run_id) DO NOTHING
            """, (run_id, approved_by, _now()))

    def create_writeback_preview(
        self, *, item_id: int, reconciliation_run_id: str, remote_fingerprint: str,
        remote_before: Mapping[str, object], payload: Mapping[str, object], diff: Mapping[str, object],
    ) -> str:
        writeback_id = str(uuid.uuid4())
        with self.connect() as db:
            db.execute("""
                INSERT INTO metadata_writebacks(
                    id, bookorbit_id, reconciliation_run_id, status, remote_fingerprint,
                    remote_before_json, payload_json, diff_json, created_at
                ) VALUES (?, ?, ?, 'preview', ?, ?, ?, ?, ?)
            """, (
                writeback_id, item_id, reconciliation_run_id, remote_fingerprint,
                json.dumps(remote_before, ensure_ascii=False, separators=(",", ":")),
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                json.dumps(diff, ensure_ascii=False, separators=(",", ":")), _now(),
            ))
        return writeback_id

    def latest_writeback_preview(self, item_id: int) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute("""
                SELECT * FROM metadata_writebacks
                WHERE bookorbit_id=? AND status='preview'
                ORDER BY created_at DESC LIMIT 1
            """, (item_id,)).fetchone()

    def complete_writeback(
        self, writeback_id: str, remote_after: Mapping[str, object], verification_errors: list[str],
    ) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE metadata_writebacks SET status=?, applied_at=?, remote_after_json=?,
                    verification_errors_json=? WHERE id=?
            """, (
                "verified" if not verification_errors else "verification_failed", _now(),
                json.dumps(remote_after, ensure_ascii=False, separators=(",", ":")),
                json.dumps(verification_errors, ensure_ascii=False), writeback_id,
            ))

    def fail_writeback(self, writeback_id: str, error_message: str) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE metadata_writebacks SET status='error', error_message=? WHERE id=?
            """, (error_message[:2000], writeback_id))

    def pending_pdf_items(self, limit: int) -> list[int]:
        with self.connect() as db:
            rows = db.execute("""
                SELECT d.bookorbit_id
                FROM dock_items d
                LEFT JOIN artifacts a ON a.id=(
                    SELECT a2.id FROM artifacts a2 WHERE a2.bookorbit_id=d.bookorbit_id
                    ORDER BY a2.acquired_at DESC, a2.id DESC LIMIT 1
                )
                LEFT JOIN ocr_documents o ON o.artifact_id=a.id AND o.status='complete'
                WHERE d.present=1 AND lower(COALESCE(d.format, ''))='pdf' AND o.id IS NULL
                ORDER BY d.bookorbit_id
                LIMIT ?
            """, (limit,)).fetchall()
        return [int(row["bookorbit_id"]) for row in rows]

    def begin_ocr_document(
        self, *, artifact_id: int, engine_version: str, model_version: str,
        page_count: int, processed_pages: list[int],
    ) -> int:
        with self.connect() as db:
            db.execute("""
                INSERT INTO ocr_documents(
                    artifact_id, engine, engine_version, model_version, status,
                    page_count, processed_pages_json, started_at
                ) VALUES (?, 'paddleocr', ?, ?, 'running', ?, ?, ?)
                ON CONFLICT(artifact_id, engine, engine_version, model_version) DO UPDATE SET
                    status='running', page_count=excluded.page_count,
                    processed_pages_json=excluded.processed_pages_json,
                    started_at=excluded.started_at, completed_at=NULL, error_message=NULL
            """, (
                artifact_id, engine_version, model_version, page_count,
                json.dumps(processed_pages), _now(),
            ))
            row = db.execute("""
                SELECT id FROM ocr_documents WHERE artifact_id=? AND engine='paddleocr'
                    AND engine_version=? AND model_version=?
            """, (artifact_id, engine_version, model_version)).fetchone()
        return int(row["id"])

    def complete_ocr_document(self, ocr_id: int, text_path: Path, result_path: Path, text_characters: int) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE ocr_documents SET status='complete', text_path=?, result_path=?,
                    text_characters=?, completed_at=? WHERE id=?
            """, (str(text_path), str(result_path), text_characters, _now(), ocr_id))

    def fail_ocr_document(self, ocr_id: int, error_message: str) -> None:
        with self.connect() as db:
            db.execute("""
                UPDATE ocr_documents SET status='error', completed_at=?, error_message=? WHERE id=?
            """, (_now(), error_message[:2000], ocr_id))

    def record_ocr_extracted_document(
        self, artifact_id: int, *, manifest: Mapping[str, object], text_path: Path,
        text_characters: int, text_lines: int, parser_version: str,
    ) -> None:
        with self.connect() as db:
            db.execute("""
                INSERT INTO extracted_documents(
                    artifact_id, parser, parser_version, manifest_json, text_path,
                    text_characters, text_lines, replacement_characters, extracted_at
                ) VALUES (?, 'paddleocr', ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(artifact_id, parser, parser_version) DO UPDATE SET
                    manifest_json=excluded.manifest_json, text_path=excluded.text_path,
                    text_characters=excluded.text_characters, text_lines=excluded.text_lines,
                    replacement_characters=0, extracted_at=excluded.extracted_at
            """, (
                artifact_id, parser_version,
                json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
                str(text_path), text_characters, text_lines, _now(),
            ))

    def pending_resolution_items(self, limit: int) -> list[int]:
        with self.connect() as db:
            rows = db.execute("""
                SELECT a.bookorbit_id
                FROM llm_packets p
                JOIN artifacts a ON a.id=p.artifact_id
                LEFT JOIN llm_runs r ON r.artifact_id=a.id AND r.status='complete'
                WHERE r.id IS NULL
                GROUP BY a.bookorbit_id
                ORDER BY a.bookorbit_id
                LIMIT ?
            """, (limit,)).fetchall()
        return [int(row["bookorbit_id"]) for row in rows]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .bookorbit import BookOrbitClient
from .acquisition import WebDavArtifactSource
from .config import ConfigurationError, Settings
from .database import Database
from .http import HttpError, Transport
from .webdav import WebDavClient
from .parsers import CalibreEbookParser
from .evidence import build_evidence_bundle
from .llm_packet import build_llm_packet, write_packet
from .llm import (
    PROMPT_VERSION, CompletionResult, localai_completer, sanitize_unknown_citations,
    validate_proposal_citations, validate_proposal_semantics,
)
from .reconciliation import MetadataReconciler, RECONCILIATION_PROMPT_VERSION
from .writeback import metadata_diff, remote_fingerprint, verify_metadata, writeback_payload
from .ocr import (
    OCR_ENGINE_VERSION, OCR_MODEL_VERSION, PreparedOcrDocument, is_scanned_pdf,
    load_worker_result, metadata_pages, pdf_page_count, render_pages,
    run_paddle_container, write_manifest, write_ocr_sections,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bookorbit-organiser")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check configuration and read-only connectivity")
    sync = sub.add_parser("sync", help="snapshot paginated Book Dock records")
    sync.add_argument("--max-pages", type=int, help="stop after this many pages; does not mark missing records")
    acquire = sub.add_parser("acquire", help="download one selected primary artifact into the private cache")
    acquire.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    parse = sub.add_parser("parse", help="extract metadata and text from one acquired artifact")
    parse.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    evidence = sub.add_parser("evidence", help="build provenance and conflict records for one parsed item")
    evidence.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    complete = sub.add_parser("complete", help="ask the configured LLM for a cited metadata proposal")
    complete.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    search = sub.add_parser("search-metadata", help="search BookOrbit's configured metadata providers")
    search.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    search.add_argument("--provider", action="append", default=[], help="provider key; repeat to restrict the search")
    search.add_argument("--results-per-provider", type=int, default=5)
    search.add_argument("--fresh", action="store_true", help="bypass BookOrbit's saved provider responses")
    reconcile = sub.add_parser("reconcile-metadata", help="assess provider candidates and produce write-back metadata")
    reconcile.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    approve = sub.add_parser("approve", help="approve the latest reviewed reconciliation for write-back")
    approve.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    preview = sub.add_parser("writeback-preview", help="show and store a metadata-only BookOrbit update preview")
    preview.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    writeback = sub.add_parser("writeback", help="apply the latest unchanged write-back preview")
    writeback.add_argument("--item", type=int, required=True, help="BookOrbit dock item ID")
    writeback.add_argument("--apply", action="store_true", required=True, help="required acknowledgement of the remote update")
    ocr = sub.add_parser("ocr-batch", help="acquire and OCR a bounded batch of scanned PDFs")
    ocr.add_argument("--item", type=int, help="process one BookOrbit item")
    ocr.add_argument("--limit", type=int, help="maximum items; defaults to BOOKORBIT_OCR_BATCH_LIMIT")
    ocr.add_argument("--all-items", action="store_true", help="process every currently pending PDF")
    ocr.add_argument("--all-pages", action="store_true", help="OCR every page instead of metadata-relevant pages")
    resolve = sub.add_parser("resolve-batch", help="run LLM and provider resolution after OCR is unloaded")
    resolve.add_argument("--limit", type=int, default=25, help="maximum locally prepared items")
    resolve.add_argument("--all-items", action="store_true", help="resolve every currently prepared item")
    phases = sub.add_parser("run-phases", help="sync, OCR in an isolated container, then resolve with LLMs")
    phases.add_argument("--max-pages", type=int, help="bounded sync for development; omit for all entries")
    phases.add_argument("--ocr-limit", type=int, help="maximum OCR items")
    phases.add_argument("--resolve-limit", type=int, default=25)
    phases.add_argument("--all-ocr-items", action="store_true", help="OCR every currently pending PDF")
    phases.add_argument("--all-resolve-items", action="store_true", help="resolve every prepared item")
    phases.add_argument("--all-pages", action="store_true")
    return parser


def _services(settings: Settings) -> tuple[BookOrbitClient, Database, Transport]:
    transport = Transport(timeout=settings.timeout_seconds)
    return BookOrbitClient(settings.bookorbit_url, settings.bookorbit_api_key, transport), Database(settings.database_path), transport


def doctor(settings: Settings) -> int:
    client, database, transport = _services(settings)
    database.migrate()
    try:
        health = client.health()
        first_page = client.list_dock_page(1, min(settings.page_size, 2))
    except HttpError as exc:
        raise RuntimeError(f"BookOrbit API check failed: {exc}") from exc
    result: dict[str, object] = {
        "bookorbit": health.get("status", "unknown"),
        "dock_items_visible": first_page.total,
        "database": "ok",
        "artifact_source": settings.artifact_source,
    }
    if settings.artifact_source == "local":
        result["artifact_root"] = "ok" if settings.dock_path and settings.dock_path.is_dir() else "unavailable"
    else:
        assert settings.webdav_url and settings.webdav_root and settings.webdav_username and settings.webdav_password
        try:
            resource = WebDavClient(settings.webdav_url, settings.webdav_root, settings.webdav_username, settings.webdav_password, transport).stat_root()
        except HttpError as exc:
            raise RuntimeError(f"WebDAV check failed: {exc}") from exc
        result["artifact_root"] = "ok" if resource.is_collection else "not-a-collection"
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("artifact_root") == "ok" else 1


def sync(settings: Settings, max_pages: int | None) -> int:
    if max_pages is not None and max_pages <= 0:
        raise ConfigurationError("--max-pages must be positive")
    client, database, _ = _services(settings)
    database.migrate()
    run_id = database.begin_sync()
    pages = items = 0
    for page in client.iter_dock_pages(settings.page_size, max_pages=max_pages):
        items += database.store_page(run_id, page.items)
        pages += 1
        print(f"stored page {page.page}: {len(page.items)} items", file=sys.stderr)
    database.complete_sync(run_id, full_scan=max_pages is None)
    print(json.dumps({"run_id": run_id, "pages": pages, "items": items, "full_scan": max_pages is None}))
    return 0


def acquire(settings: Settings, item_id: int) -> int:
    if settings.artifact_source != "webdav":
        raise ConfigurationError("The acquire command currently requires the WebDAV artifact source")
    client, database, transport = _services(settings)
    database.migrate()
    item = client.get_dock_item(item_id)
    run_id = database.begin_sync()
    database.store_page(run_id, [item])
    database.complete_sync(run_id, full_scan=False)
    assert settings.webdav_url and settings.webdav_root and settings.webdav_username and settings.webdav_password
    webdav = WebDavClient(settings.webdav_url, settings.webdav_root, settings.webdav_username, settings.webdav_password, transport)
    source = WebDavArtifactSource(webdav, settings.cache_path, settings.maximum_artifact_bytes)
    resolved = source.resolve_primary(item)
    artifact = source.acquire(resolved)
    database.record_artifact(artifact)
    print(json.dumps({
        "item_id": item_id,
        "format": artifact.resolved.format,
        "size": artifact.size,
        "sha256": artifact.sha256,
        "cache_path": str(artifact.path),
    }, indent=2, sort_keys=True))
    return 0


def parse_item(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    artifact = database.latest_artifact(item_id)
    if artifact is None:
        raise RuntimeError(f"No acquired artifact exists for item {item_id}")
    format = artifact["format"]
    if not isinstance(format, str):
        raise RuntimeError("Acquired artifact has no format")
    output = settings.extracted_path / artifact["sha256"]
    parsed = CalibreEbookParser().parse(Path(artifact["cache_path"]), format, output)
    database.record_extracted_document(artifact["id"], parsed)
    print(json.dumps({
        "item_id": item_id,
        "format": parsed.format,
        "metadata_fields": sorted(parsed.metadata),
        "text_characters": parsed.text_characters,
        "text_lines": parsed.text_lines,
        "replacement_characters": parsed.replacement_characters,
        "section_count": parsed.section_count,
        "spine_documents": parsed.spine_documents,
    }, indent=2, sort_keys=True))
    return 0


def build_item_evidence(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    context = database.evidence_context(item_id)
    if context is None:
        raise RuntimeError(f"No parsed artifact exists for item {item_id}")
    manifest = context["manifest"]
    sections_value = manifest.get("sections_path") if isinstance(manifest, dict) else None
    sections_path = Path(sections_value) if isinstance(sections_value, str) else None
    bundle = build_evidence_bundle(
        item_id=item_id,
        artifact_sha256=str(context["sha256"]),
        artifact_format=str(context["format"]),
        artifact_size=int(context["actual_size"]),
        dock_item=context["dock_item"],  # type: ignore[arg-type]
        manifest=manifest,  # type: ignore[arg-type]
        text_path=Path(str(context["text_path"])),
        sections_path=sections_path,
    )
    database.record_evidence_bundle(int(context["artifact_id"]), bundle)
    packet_summary: dict[str, object] = {"passage_count": 0, "packet_sha256": None}
    if sections_path and sections_path.is_file():
        packet = build_llm_packet(bundle, sections_path)
        packet_path = sections_path.parent / "llm-packet.json"
        packet_sha256, byte_count = write_packet(packet, packet_path)
        database.record_llm_packet(int(context["artifact_id"]), packet, packet_path, packet_sha256, byte_count)
        packet_summary = {"passage_count": len(packet.passages), "packet_sha256": packet_sha256}
    by_source: dict[str, int] = {}
    for candidate in bundle.evidence:
        by_source[str(candidate.source)] = by_source.get(str(candidate.source), 0) + 1
    print(json.dumps({
        "item_id": item_id,
        "evidence_count": len(bundle.evidence),
        "conflict_count": len(bundle.conflicts),
        "fields": sorted({candidate.field for candidate in bundle.evidence}),
        "by_source": by_source,
        **packet_summary,
    }, indent=2, sort_keys=True))
    return 0


def complete_item(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    packet_row = database.latest_llm_packet(item_id)
    if packet_row is None:
        raise RuntimeError(f"No LLM evidence packet exists for item {item_id}")
    packet_path = Path(packet_row["packet_path"])
    try:
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("The stored LLM packet is unavailable or invalid") from exc
    if not isinstance(packet, dict):
        raise RuntimeError("The stored LLM packet is not an object")
    completer = localai_completer(
        base_url=settings.llm_base_url,
        model_name=settings.llm_model,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_seconds,
    )
    run_id = database.begin_llm_run(
        artifact_id=int(packet_row["artifact_id"]),
        packet_sha256=str(packet_row["packet_sha256"]),
        prompt_version=PROMPT_VERSION,
        provider=completer.provider_name,
        model=completer.model_name,
    )
    try:
        result = completer.complete(packet)
        sanitized, citation_warnings = sanitize_unknown_citations(result.proposal, packet)
        result = CompletionResult(sanitized, result.usage, result.response_metadata)
        validation_errors = validate_proposal_citations(result.proposal, packet) + validate_proposal_semantics(result.proposal)
        database.complete_llm_run(run_id, result, validation_errors)
    except Exception as exc:
        database.fail_llm_run(run_id, str(exc))
        raise RuntimeError(f"LLM completion failed: {exc}") from exc
    print(json.dumps({
        "run_id": run_id,
        "item_id": item_id,
        "model": completer.model_name,
        "status": "invalid" if validation_errors else "complete",
        "fields": [
            {"field": field.field, "confidence": field.confidence, "citation_count": len(field.evidence_ids) + len(field.passage_ids)}
            for field in result.proposal.fields
        ],
        "needs_human_review": result.proposal.needs_human_review or bool(validation_errors),
        "review_reason_count": len(result.proposal.review_reasons),
        "validation_error_count": len(validation_errors),
        "citation_warning_count": len(citation_warnings),
        "usage": result.usage,
    }, indent=2, sort_keys=True))
    return 1 if validation_errors else 0


def search_metadata(
    settings: Settings, item_id: int, providers: list[str], results_per_provider: int, fresh: bool,
) -> int:
    client, database, _ = _services(settings)
    database.migrate()
    context = database.latest_valid_proposal(item_id)
    if context is None:
        raise RuntimeError(f"No valid local metadata proposal exists for item {item_id}")
    proposal = context["proposal"]
    if not isinstance(proposal, dict) or not isinstance(proposal.get("fields"), list):
        raise RuntimeError("The stored metadata proposal is invalid")
    values = {
        field.get("field"): field.get("value")
        for field in proposal["fields"]
        if isinstance(field, dict) and isinstance(field.get("field"), str)
    }
    title = values.get("title") if isinstance(values.get("title"), str) else None
    authors = values.get("authors")
    author = authors[0] if isinstance(authors, list) and authors and isinstance(authors[0], str) else None
    isbn = next((value for value in (values.get("isbn13"), values.get("isbn10")) if isinstance(value, str)), None)
    format_value = str(context.get("format") or "").lower()
    media_kind = "audiobook" if format_value in {"m4b", "mp3", "m4a", "opus", "ogg", "flac"} else "ebook"
    available = client.list_metadata_providers()
    available_keys = {
        provider["key"] for provider in available
        if isinstance(provider.get("key"), str)
    }
    unknown = sorted(set(providers) - available_keys)
    if unknown:
        raise RuntimeError(f"Metadata providers are not enabled in BookOrbit: {', '.join(unknown)}")
    query = {
        "title": title, "author": author, "isbn": isbn, "media_kind": media_kind,
        "results_per_provider": results_per_provider,
    }
    run_id = database.begin_metadata_search(
        artifact_id=int(context["artifact_id"]), llm_run_id=str(context["llm_run_id"]),
        query=query, providers=providers, fresh=fresh,
    )
    try:
        result = client.search_metadata(
            title=title, author=author, isbn=isbn, media_kind=media_kind,
            providers=tuple(providers), results_per_provider=results_per_provider, fresh=fresh,
        )
        database.complete_metadata_search(run_id, result.candidates, result.provider_outcomes)
    except Exception as exc:
        database.fail_metadata_search(run_id, str(exc))
        raise RuntimeError(f"BookOrbit metadata search failed: {exc}") from exc

    candidate_summaries = []
    for candidate in result.candidates:
        metadata = candidate.get("metadata")
        source = metadata if isinstance(metadata, dict) else candidate
        candidate_summaries.append({
            "provider": candidate.get("provider"),
            "id": candidate.get("id") or candidate.get("providerId"),
            "title": source.get("title"),
            "authors": source.get("authors"),
        })
    print(json.dumps({
        "run_id": run_id,
        "item_id": item_id,
        "query": query,
        "requested_providers": providers or "all-enabled",
        "enabled_provider_count": len(available_keys),
        "candidate_count": len(result.candidates),
        "candidates": candidate_summaries,
        "provider_outcomes": result.provider_outcomes,
        "bookorbit_entry_updated": False,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def reconcile_metadata(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    context = database.latest_metadata_search(item_id)
    if context is None:
        raise RuntimeError(f"No completed metadata search exists for item {item_id}")
    candidates = context["candidates"]
    if not isinstance(candidates, list) or any(not isinstance(item, dict) for item in candidates):
        raise RuntimeError("Stored metadata candidates are invalid")
    local_proposal = context["local_proposal"]
    if not isinstance(local_proposal, dict):
        raise RuntimeError("Stored local proposal is invalid")
    reconciler = MetadataReconciler(
        base_url=settings.llm_base_url, model=settings.llm_model,
        api_key=settings.llm_api_key, timeout=settings.llm_timeout_seconds,
    )
    run_id = database.begin_reconciliation(
        artifact_id=int(context["artifact_id"]), llm_run_id=str(context["llm_run_id"]),
        search_run_id=str(context["search_run_id"]), prompt_version=RECONCILIATION_PROMPT_VERSION,
        model=reconciler.model_name,
    )
    try:
        result = reconciler.reconcile(local_proposal, candidates)
        database.complete_reconciliation(run_id, result)
    except Exception as exc:
        database.fail_reconciliation(run_id, str(exc))
        raise RuntimeError(f"Metadata reconciliation failed: {exc}") from exc
    print(json.dumps({
        "run_id": run_id,
        "item_id": item_id,
        "search_run_id": context["search_run_id"],
        "status": result.status,
        "candidate_assessments": [assessment.model_dump() for assessment in result.proposal.candidate_assessments],
        "metadata": result.proposal.metadata.model_dump(),
        "unresolved_conflicts": result.proposal.unresolved_conflicts,
        "review_reasons": result.proposal.review_reasons,
        "validation_errors": list(result.validation_errors),
        "bookorbit_entry_updated": False,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.status == "ready" else 2


def approve_metadata(settings: Settings, item_id: int) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    reconciliation = database.latest_reconciliation(item_id)
    if reconciliation is None:
        raise RuntimeError(f"No completed reconciliation exists for item {item_id}")
    if reconciliation["status"] == "no_match":
        raise RuntimeError("A no-match reconciliation cannot be approved")
    errors = reconciliation["validation_errors"]
    if isinstance(errors, list) and errors:
        raise RuntimeError("Reconciliation has validation errors and cannot be approved")
    database.approve_reconciliation(str(reconciliation["id"]))
    print(json.dumps({
        "item_id": item_id, "reconciliation_run_id": reconciliation["id"],
        "status": reconciliation["status"], "approved": True,
    }, indent=2, sort_keys=True))
    return 0


def preview_writeback(settings: Settings, item_id: int) -> int:
    client, database, _ = _services(settings)
    database.migrate()
    reconciliation = database.latest_reconciliation(item_id)
    if reconciliation is None:
        raise RuntimeError(f"No completed reconciliation exists for item {item_id}")
    if reconciliation["status"] != "ready" and not reconciliation["approved_at"]:
        raise RuntimeError("Reconciliation is not ready and has not been explicitly approved")
    errors = reconciliation["validation_errors"]
    if isinstance(errors, list) and errors:
        raise RuntimeError("Reconciliation has validation errors")
    proposal = reconciliation["proposal"]
    if not isinstance(proposal, dict):
        raise RuntimeError("Stored reconciliation proposal is invalid")
    payload = writeback_payload(proposal)
    remote = client.get_dock_item(item_id)
    diff = metadata_diff(remote.get("selectedMetadata"), payload)
    writeback_id = database.create_writeback_preview(
        item_id=item_id, reconciliation_run_id=str(reconciliation["id"]),
        remote_fingerprint=remote_fingerprint(remote), remote_before=remote,
        payload=payload, diff=diff,
    )
    print(json.dumps({
        "writeback_id": writeback_id, "item_id": item_id,
        "reconciliation_run_id": reconciliation["id"], "diff": diff,
        "changed_field_count": len(diff), "bookorbit_entry_updated": False,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def apply_writeback(settings: Settings, item_id: int) -> int:
    client, database, _ = _services(settings)
    database.migrate()
    preview = database.latest_writeback_preview(item_id)
    if preview is None:
        raise RuntimeError("No unapplied write-back preview exists; run writeback-preview first")
    remote = client.get_dock_item(item_id)
    if remote_fingerprint(remote) != preview["remote_fingerprint"]:
        raise RuntimeError("BookOrbit item changed after preview; create and inspect a new preview")
    payload = json.loads(preview["payload_json"])
    if not isinstance(payload, dict):
        raise RuntimeError("Stored write-back payload is invalid")
    try:
        client.update_dock_metadata(item_id, payload)
        verified = client.get_dock_item(item_id)
        verification_errors = verify_metadata(verified, payload)
        database.complete_writeback(preview["id"], verified, verification_errors)
    except Exception as exc:
        database.fail_writeback(preview["id"], str(exc))
        raise RuntimeError(f"BookOrbit write-back failed: {exc}") from exc
    print(json.dumps({
        "writeback_id": preview["id"], "item_id": item_id,
        "status": "verified" if not verification_errors else "verification_failed",
        "verification_errors": verification_errors, "bookorbit_entry_updated": True,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if not verification_errors else 1


def ocr_batch(
    settings: Settings, *, item_id: int | None, limit: int | None,
    all_items: bool, all_pages: bool,
) -> int:
    if settings.artifact_source != "webdav":
        raise ConfigurationError("OCR batch acquisition currently requires WebDAV")
    _, database, _ = _services(settings)
    database.migrate()
    if item_id is not None and all_items:
        raise ConfigurationError("--item and --all-items cannot be used together")
    if limit is not None and all_items:
        raise ConfigurationError("--limit and --all-items cannot be used together")
    effective_limit = 1_000_000 if all_items else (limit or settings.ocr_batch_limit)
    if effective_limit <= 0:
        raise ConfigurationError("OCR limit must be positive")
    item_ids = [item_id] if item_id is not None else database.pending_pdf_items(effective_limit)
    prepared: list[PreparedOcrDocument] = []
    skipped: list[dict[str, object]] = []
    workspace = Path.cwd().resolve()
    for current_item_id in item_ids:
        artifact = database.latest_artifact(current_item_id)
        if artifact is None:
            try:
                acquire(settings, current_item_id)
                artifact = database.latest_artifact(current_item_id)
            except Exception as exc:
                skipped.append({"item_id": current_item_id, "reason": f"acquisition failed: {exc}"})
                continue
        if artifact is None or str(artifact["format"]).lower() != "pdf":
            skipped.append({"item_id": current_item_id, "reason": "not an acquired PDF"})
            continue
        pdf_path = Path(str(artifact["cache_path"])).resolve()
        try:
            if not is_scanned_pdf(pdf_path):
                skipped.append({"item_id": current_item_id, "reason": "PDF already has a usable text layer"})
                continue
            page_count = pdf_page_count(pdf_path)
            pages = tuple(range(1, page_count + 1)) if all_pages else metadata_pages(page_count)
            output_dir = (settings.extracted_path.parent / "ocr" / str(artifact["sha256"])).resolve()
            render_pages(pdf_path, output_dir, pages)
            (output_dir / "result.json").unlink(missing_ok=True)
            (output_dir / "content.txt").unlink(missing_ok=True)
            ocr_id = database.begin_ocr_document(
                artifact_id=int(artifact["id"]), engine_version=OCR_ENGINE_VERSION,
                model_version=OCR_MODEL_VERSION, page_count=page_count, processed_pages=list(pages),
            )
            prepared.append(PreparedOcrDocument(
                current_item_id, int(artifact["id"]), str(artifact["sha256"]),
                page_count, pages, output_dir, ocr_id,
            ))
        except Exception as exc:
            skipped.append({"item_id": current_item_id, "reason": str(exc)})
    if not prepared:
        print(json.dumps({"prepared": 0, "completed": 0, "skipped": skipped}, ensure_ascii=False, indent=2))
        return 0
    manifest = write_manifest(prepared, workspace)
    container_error: Exception | None = None
    try:
        run_paddle_container(image=settings.ocr_image, device=settings.ocr_device, workspace=workspace, manifest=manifest)
    except Exception as exc:
        container_error = exc
    completed = 0
    for document in prepared:
        try:
            text_path, result_path, characters = load_worker_result(document)
            sections_path = document.output_dir / "sections.json"
            section_count = write_ocr_sections(result_path, sections_path)
            text = text_path.read_text(encoding="utf-8")
            database.complete_ocr_document(document.ocr_id, text_path, result_path, characters)
            database.record_ocr_extracted_document(
                document.artifact_id,
                manifest={
                    "format": "pdf", "metadata": {}, "sections_path": str(sections_path),
                    "section_count": section_count, "page_count": document.page_count,
                    "ocr_engine": "paddleocr", "ocr_engine_version": OCR_ENGINE_VERSION,
                    "ocr_model_version": OCR_MODEL_VERSION,
                },
                text_path=text_path, text_characters=characters,
                text_lines=len(text.splitlines()), parser_version=f"{OCR_ENGINE_VERSION}:{OCR_MODEL_VERSION}",
            )
            build_item_evidence(settings, document.item_id)
            completed += 1
        except Exception as exc:
            database.fail_ocr_document(document.ocr_id, str(exc if container_error is None else container_error))
            skipped.append({"item_id": document.item_id, "reason": str(exc)})
    print(json.dumps({
        "prepared": len(prepared), "completed": completed, "skipped": skipped,
        "paddle_process_exited": True, "llm_safe_to_start": True,
    }, ensure_ascii=False, indent=2))
    return 0 if completed == len(prepared) else 1


def resolve_batch(settings: Settings, limit: int, *, all_items: bool = False) -> int:
    _, database, _ = _services(settings)
    database.migrate()
    if limit <= 0:
        raise ConfigurationError("Resolution limit must be positive")
    item_ids = database.pending_resolution_items(1_000_000 if all_items else limit)
    results: list[dict[str, object]] = []
    failures = 0
    for item_id in item_ids:
        try:
            completion_status = complete_item(settings, item_id)
            if completion_status:
                raise RuntimeError("LLM proposal validation failed")
            search_metadata(settings, item_id, [], 5, False)
            reconciliation_status = reconcile_metadata(settings, item_id)
            results.append({"item_id": item_id, "status": "ready" if reconciliation_status == 0 else "review"})
        except Exception as exc:
            failures += 1
            results.append({"item_id": item_id, "status": "error", "error": str(exc)})
    print(json.dumps({"processed": len(item_ids), "failures": failures, "items": results}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


def run_phases(
    settings: Settings, *, max_pages: int | None, ocr_limit: int | None,
    resolve_limit: int, all_ocr_items: bool, all_resolve_items: bool,
    all_pages: bool,
) -> int:
    if sync(settings, max_pages):
        return 1
    if ocr_batch(
        settings, item_id=None, limit=ocr_limit,
        all_items=all_ocr_items, all_pages=all_pages,
    ):
        return 1
    # PaddleOCR ran only inside `docker run --rm`; returning from ocr_batch means
    # that process and its CUDA context are gone before LocalAI is contacted.
    return resolve_batch(settings, resolve_limit, all_items=all_resolve_items)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.command == "doctor":
            return doctor(settings)
        if args.command == "sync":
            return sync(settings, args.max_pages)
        if args.command == "acquire":
            return acquire(settings, args.item)
        if args.command == "parse":
            return parse_item(settings, args.item)
        if args.command == "evidence":
            return build_item_evidence(settings, args.item)
        if args.command == "complete":
            return complete_item(settings, args.item)
        if args.command == "search-metadata":
            return search_metadata(settings, args.item, args.provider, args.results_per_provider, args.fresh)
        if args.command == "reconcile-metadata":
            return reconcile_metadata(settings, args.item)
        if args.command == "approve":
            return approve_metadata(settings, args.item)
        if args.command == "writeback-preview":
            return preview_writeback(settings, args.item)
        if args.command == "writeback":
            return apply_writeback(settings, args.item)
        if args.command == "ocr-batch":
            return ocr_batch(
                settings, item_id=args.item, limit=args.limit,
                all_items=args.all_items, all_pages=args.all_pages,
            )
        if args.command == "resolve-batch":
            return resolve_batch(settings, args.limit, all_items=args.all_items)
        if args.command == "run-phases":
            return run_phases(
                settings, max_pages=args.max_pages, ocr_limit=args.ocr_limit,
                resolve_limit=args.resolve_limit, all_ocr_items=args.all_ocr_items,
                all_resolve_items=args.all_resolve_items, all_pages=args.all_pages,
            )
        return 2
    except (ConfigurationError, HttpError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


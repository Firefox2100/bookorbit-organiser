# bookorbit-organiser

A tool to help organise books in the BookOrbit Library Dock.

## Development

The project targets Python 3.12 or newer, uses `uv` for environment and lockfile management, and derives its package version from Git through `hatch-vcs`.

```bash
uv sync --python 3.12
uv run python -m unittest discover -s tests -v
uv run bookorbit-organiser doctor
```

`uv sync` creates the development environment at `.venv`. Runtime configuration belongs in an ignored `.env`; start from `.env.example` and never commit credentials or book data.

The current read-only item pipeline is intentionally explicit:

```bash
uv run bookorbit-organiser acquire --item ITEM_ID
uv run bookorbit-organiser parse --item ITEM_ID
uv run bookorbit-organiser evidence --item ITEM_ID
uv run bookorbit-organiser complete --item ITEM_ID
uv run bookorbit-organiser search-metadata --item ITEM_ID
uv run bookorbit-organiser reconcile-metadata --item ITEM_ID
uv run bookorbit-organiser approve --item ITEM_ID
uv run bookorbit-organiser writeback-preview --item ITEM_ID
uv run bookorbit-organiser writeback --item ITEM_ID --apply
uv run bookorbit-organiser ocr-batch --item ITEM_ID
uv run bookorbit-organiser resolve-batch --limit 25
uv run bookorbit-organiser run-phases --ocr-limit 25 --resolve-limit 25
uv run bookorbit-organiser run-phases --all-ocr-items --all-resolve-items
```

Acquired files, extracted text, live metadata snapshots, and evidence values remain under ignored runtime storage. Repository tests use invented synthetic values only.

For MOBI/AZW inputs, parsing also creates a normalized EPUB in runtime storage, walks its spine in reading order, and preserves headings and section locators. The evidence command selects a bounded set of likely title, copyright, colophon, contents, and opening passages and writes a provider-neutral `llm-packet.json`. Passage text is treated as untrusted data; creating the packet does not contact an LLM provider.

`complete` uses an interchangeable LangChain chat model and validates every model-supplied evidence and passage citation before storing a proposal. It does not update BookOrbit. The default development provider is the OpenAI-compatible LocalAI endpoint at `http://127.0.0.1:8081/v1`; configure it with the `LLM_*` variables in `.env.example`.

`search-metadata` sends the latest valid local title, primary author, ISBN, and media kind to BookOrbit's configured metadata providers, consumes its SSE result stream, and stores every raw candidate and provider outcome in SQLite. It does not update the Book Dock entry. Repeat `--provider KEY` to restrict providers, or use `--fresh` to ask BookOrbit to bypass its metadata-search cache.

`reconcile-metadata` asks the configured LLM to classify every result from the latest search as the correct edition, the same work in another edition, a wrong book, or uncertain. Only accepted whole records may supply final values. Edition-specific values require a correct-edition match, and unresolved important disagreements produce `review` rather than `ready`. The reconciled record and its audit trail are stored locally; this command still does not write to BookOrbit.

Write-back is deliberately staged. A `review` result needs an explicit `approve`; a `ready` result does not. `writeback-preview` reads the live dock item, stores its fingerprint and complete pre-change snapshot, and prints a field-level diff. `writeback --apply` refuses to run if the remote item changed after preview, patches only `selectedMetadata`, reads the item back, verifies every proposed field, and stores the complete audit result. It never finalizes, moves, renames, or rewrites the book file.

## Scanned PDF phases

Build the local Volta-compatible OCR image from the international PaddlePaddle image:

```bash
docker build -f docker/paddleocr/Dockerfile -t bookorbit-paddleocr:3.2.1-cu118 .
```

`ocr-batch` detects image-only PDFs, renders a bounded metadata-page set, and runs PaddleOCR in a disposable Docker process. Use `--all-pages` only when full searchable content is required. OCR text, page JSON, model versions, and state are persisted before the container exits. `resolve-batch` starts LocalAI only from completed evidence packets. `run-phases` performs paginated sync, OCR, waits for the OCR container (and its CUDA context) to exit, then starts LLM resolution. The default OCR batch limit is 25; use the explicit `--all-ocr-items` and `--all-resolve-items` switches for a complete collection run, and tune `BOOKORBIT_OCR_DEVICE`, `BOOKORBIT_OCR_BATCH_LIMIT`, and `BOOKORBIT_OCR_IMAGE` in the environment.

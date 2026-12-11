"""Configuration with no third-party dependency and no secret logging."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlparse


class ConfigurationError(ValueError):
    """Configuration is absent or unsafe."""


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load a conservative KEY=VALUE file without overriding the process environment."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigurationError("Could not read .env") from exc
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ConfigurationError(f"Invalid .env entry on line {number}")
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key.replace("_", "a").isalnum() or key[0].isdigit():
            raise ConfigurationError(f"Invalid .env key on line {number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _secret(name: str) -> str | None:
    direct = os.getenv(name)
    file_name = os.getenv(f"{name}_FILE")
    if direct and file_name:
        raise ConfigurationError(f"Set only one of {name} and {name}_FILE")
    if file_name:
        try:
            value = Path(file_name).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigurationError(f"Could not read {name}_FILE") from exc
        return value or None
    return direct or None


def _positive_int(name: str, default: int, maximum: int | None = None) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if value <= 0 or (maximum is not None and value > maximum):
        suffix = f" and at most {maximum}" if maximum else ""
        raise ConfigurationError(f"{name} must be positive{suffix}")
    return value


def _https_url(name: str, required: bool = True) -> str | None:
    value = os.getenv(name)
    if not value:
        if required:
            raise ConfigurationError(f"{name} is required")
        return None
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ConfigurationError(f"{name} must be an HTTPS URL")
    return value.rstrip("/")


@dataclass(frozen=True, slots=True)
class Settings:
    bookorbit_url: str
    bookorbit_api_key: str
    database_path: Path
    cache_path: Path
    artifact_source: str
    dock_path: Path | None
    webdav_url: str | None
    webdav_root: str | None
    webdav_username: str | None
    webdav_password: str | None
    page_size: int
    timeout_seconds: int
    maximum_artifact_bytes: int
    extracted_path: Path
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_seconds: int
    ocr_device: str
    ocr_batch_limit: int
    ocr_image: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        source = os.getenv("BOOKORBIT_ARTIFACT_SOURCE", "webdav").lower()
        if source not in {"local", "webdav"}:
            raise ConfigurationError("BOOKORBIT_ARTIFACT_SOURCE must be local or webdav")
        api_key = _secret("BOOKORBIT_API_KEY")
        if not api_key:
            raise ConfigurationError("BOOKORBIT_API_KEY or BOOKORBIT_API_KEY_FILE is required")

        dock_path = Path(os.environ["BOOKORBIT_DOCK_PATH"]).resolve() if source == "local" and os.getenv("BOOKORBIT_DOCK_PATH") else None
        if source == "local" and dock_path is None:
            raise ConfigurationError("BOOKORBIT_DOCK_PATH is required for local artifacts")

        webdav_url = _https_url("BOOKORBIT_WEBDAV_URL", required=source == "webdav")
        webdav_root = os.getenv("BOOKORBIT_WEBDAV_ROOT", "/").strip() if source == "webdav" else None
        if webdav_root and not webdav_root.startswith("/"):
            raise ConfigurationError("BOOKORBIT_WEBDAV_ROOT must start with /")
        webdav_username = _secret("WEBDAV_USERNAME") if source == "webdav" else None
        webdav_password = _secret("WEBDAV_PASSWORD") if source == "webdav" else None
        if source == "webdav" and (not webdav_username or not webdav_password):
            raise ConfigurationError("WEBDAV_USERNAME and WEBDAV_PASSWORD are required for WebDAV")

        return cls(
            bookorbit_url=_https_url("BOOKORBIT_URL") or "",
            bookorbit_api_key=api_key,
            database_path=Path(os.getenv("BOOKORBIT_ORGANISER_DB", "data/bookorbit-organiser.sqlite3")),
            cache_path=Path(os.getenv("BOOKORBIT_CACHE_PATH", "cache/artifacts")),
            artifact_source=source,
            dock_path=dock_path,
            webdav_url=webdav_url,
            webdav_root=webdav_root,
            webdav_username=webdav_username,
            webdav_password=webdav_password,
            page_size=_positive_int("BOOKORBIT_PAGE_SIZE", 100, maximum=500),
            timeout_seconds=_positive_int("BOOKORBIT_TIMEOUT_SECONDS", 30, maximum=90),
            maximum_artifact_bytes=_positive_int("BOOKORBIT_MAX_ARTIFACT_BYTES", 4 * 1024 * 1024 * 1024),
            extracted_path=Path(os.getenv("BOOKORBIT_EXTRACTED_PATH", "data/extracted")),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "qwen4-35b-a3b-heretic"),
            llm_api_key=_secret("LLM_API_KEY") or "localai",
            llm_timeout_seconds=_positive_int("LLM_TIMEOUT_SECONDS", 180, maximum=900),
            ocr_device=os.getenv("BOOKORBIT_OCR_DEVICE", "gpu:0").strip(),
            ocr_batch_limit=_positive_int("BOOKORBIT_OCR_BATCH_LIMIT", 25, maximum=10000),
            ocr_image=os.getenv("BOOKORBIT_OCR_IMAGE", "bookorbit-paddleocr:3.2.1-cu118").strip(),
        )


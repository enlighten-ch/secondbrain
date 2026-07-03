"""Fetch ChatGPT data exports from Gmail export-ready messages."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_GMAIL_SUBJECT = "ChatGPT - Your data export is ready"
DEFAULT_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


@dataclass(frozen=True)
class GmailExportConfig:
    credentials_path: Path
    token_path: Path
    scopes: list[str]
    subject: str
    newer_than_days: int
    from_addresses: list[str]
    download_dir: Path
    extract_dir: Path
    manifest_path: Path
    keep_zip: bool
    auto_extract: bool
    download_strategy: str
    user_download: "UserDownloadConfig"


@dataclass(frozen=True)
class UserDownloadConfig:
    enabled: bool
    downloads_dir: Path
    open_command: str
    wait_timeout_seconds: int
    auto_register_latest_zip: bool


@dataclass(frozen=True)
class ExportMessage:
    message_id: str
    thread_id: str
    subject: str
    from_address: str
    received_at: str
    download_url: str
    download_url_hash: str


@dataclass(frozen=True)
class FetchResult:
    message: ExportMessage | None
    status: str
    planned_path: Path | None = None
    downloaded_path: Path | None = None
    extracted_dir: Path | None = None
    suggested_filename: str = ""
    sha256: str = ""
    reason: str = ""
    user_action_required: str = ""
    download_url_hash: str = ""
    dry_run: bool = False


class GmailExportError(RuntimeError):
    """Base class for Gmail export failures."""


class ExportLinkNotFoundError(GmailExportError):
    """Raised when an export-ready email does not contain a download link."""


def config_from_mapping(cfg: dict[str, Any], *, base_dir: Path) -> GmailExportConfig:
    query_cfg = cfg.get("query", {}) or {}
    user_download_cfg = cfg.get("user_download", {}) or {}
    download_dir = _resolve_path(cfg.get("download_dir", "./imports/chatgpt_exports"), base_dir)
    extract_dir = _resolve_path(
        cfg.get("extract_dir", str(download_dir / "extracted")),
        base_dir,
    )
    return GmailExportConfig(
        credentials_path=_resolve_path(cfg.get("credentials_path", "./secrets/google_oauth_client.json"), base_dir),
        token_path=_resolve_path(cfg.get("token_path", "./secrets/gmail_token.json"), base_dir),
        scopes=list(cfg.get("scopes") or DEFAULT_SCOPES),
        subject=str(query_cfg.get("subject") or DEFAULT_GMAIL_SUBJECT),
        newer_than_days=int(query_cfg.get("newer_than_days") or cfg.get("newer_than_days") or 14),
        from_addresses=[str(item) for item in (query_cfg.get("from_addresses") or [])],
        download_dir=download_dir,
        extract_dir=extract_dir,
        manifest_path=_resolve_path(cfg.get("manifest_path", str(download_dir / ".manifest.json")), base_dir),
        keep_zip=bool(cfg.get("keep_zip", True)),
        auto_extract=bool(cfg.get("auto_extract", True)),
        download_strategy=str(cfg.get("download_strategy") or "manual"),
        user_download=UserDownloadConfig(
            enabled=bool(user_download_cfg.get("enabled", True)),
            downloads_dir=_resolve_path(
                user_download_cfg.get("downloads_dir", "~/Downloads"),
                base_dir,
            ),
            open_command=str(user_download_cfg.get("open_command") or "xdg-open"),
            wait_timeout_seconds=int(user_download_cfg.get("wait_timeout_seconds") or 0),
            auto_register_latest_zip=bool(user_download_cfg.get("auto_register_latest_zip", False)),
        ),
    )


def build_gmail_query(config: GmailExportConfig, *, newer_than_days: int | None = None) -> str:
    days = int(newer_than_days or config.newer_than_days)
    parts = [f'subject:"{config.subject}"', f"newer_than:{days}d"]
    if config.from_addresses:
        from_part = " OR ".join(f"from:{address}" for address in config.from_addresses)
        parts.append(f"({from_part})")
    return " ".join(parts)


def fetch_latest_export(
    config: GmailExportConfig,
    *,
    dry_run: bool = False,
    force: bool = False,
    limit: int = 5,
    newer_than_days: int | None = None,
    service: Any | None = None,
) -> FetchResult:
    service = service or build_gmail_service(config)
    query = build_gmail_query(config, newer_than_days=newer_than_days)
    messages = search_messages(service, query, limit=limit)
    manifest = ExportManifest(config.manifest_path)

    if not messages:
        return FetchResult(None, "no_email", reason="No matching Gmail messages found.", dry_run=dry_run)

    last_error = ""
    for raw in messages:
        try:
            message = parse_export_message(raw)
        except ExportLinkNotFoundError as exc:
            last_error = str(exc)
            continue
        planned_path = planned_zip_path(config.download_dir, message)
        if not force and manifest.has_record(message.message_id, message.download_url_hash):
            if planned_path.exists():
                return FetchResult(
                    message,
                    "already_registered",
                    planned_path=planned_path,
                    downloaded_path=planned_path,
                    download_url_hash=message.download_url_hash,
                    reason="Manifest already contains this export.",
                )
        if dry_run:
            return FetchResult(
                message,
                "would_request_download",
                planned_path=planned_path,
                user_action_required="download_chatgpt_export",
                download_url_hash=message.download_url_hash,
                dry_run=True,
            )
        return FetchResult(
            message,
            "download_required",
            planned_path=planned_path,
            user_action_required="download_chatgpt_export",
            download_url_hash=message.download_url_hash,
            reason="Open the export link in a normal browser, then register the downloaded zip.",
        )

    return FetchResult(None, "no_link", reason=last_error or "No message contained a data export link.", dry_run=dry_run)


def open_export_link(config: GmailExportConfig, message: ExportMessage) -> None:
    if not config.user_download.enabled:
        raise GmailExportError("User download flow is disabled by config: gmail_export.user_download.enabled=false")
    subprocess.Popen(
        [config.user_download.open_command, message.download_url],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def register_downloaded_zip(
    config: GmailExportConfig,
    zip_path: Path,
    message: ExportMessage,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> FetchResult:
    source = zip_path.expanduser()
    if not source.exists():
        raise GmailExportError(f"Downloaded zip not found: {source}")
    if source.suffix.lower() != ".zip":
        raise GmailExportError(f"Downloaded export must be a .zip file: {source}")

    manifest = ExportManifest(config.manifest_path)
    target = planned_zip_path(config.download_dir, message)
    sha256 = hash_file(source)
    if not force and manifest.has_record(message.message_id, message.download_url_hash) and target.exists():
        return FetchResult(
            message,
            "already_registered",
            planned_path=target,
            downloaded_path=target,
            sha256=sha256,
            download_url_hash=message.download_url_hash,
            reason="Manifest already contains this export.",
            dry_run=dry_run,
        )

    if dry_run:
        return FetchResult(
            message,
            "would_register",
            planned_path=target,
            downloaded_path=target,
            sha256=sha256,
            download_url_hash=message.download_url_hash,
            dry_run=True,
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    extracted_dir = extract_export_zip(target, config.extract_dir / target.stem) if config.auto_extract else None
    manifest.record(
        message,
        zip_path=target,
        sha256=sha256,
        suggested_filename=source.name,
        extracted_dir=extracted_dir,
        download_strategy="manual",
        registered_from=source,
    )
    manifest.save()
    return FetchResult(
        message,
        "registered",
        planned_path=target,
        downloaded_path=target,
        extracted_dir=extracted_dir,
        suggested_filename=source.name,
        sha256=sha256,
        download_url_hash=message.download_url_hash,
    )


def build_gmail_service(config: GmailExportConfig):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover - depends on optional runtime package
        raise GmailExportError(
            "Google Gmail API dependencies are not installed. Install google-api-python-client, "
            "google-auth-oauthlib, and google-auth-httplib2."
        ) from exc

    creds = None
    if config.token_path.exists():
        creds = Credentials.from_authorized_user_file(str(config.token_path), config.scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not config.credentials_path.exists():
                raise GmailExportError(f"Google OAuth client file not found: {config.credentials_path}")
            flow = InstalledAppFlow.from_client_secrets_file(str(config.credentials_path), config.scopes)
            creds = flow.run_local_server(port=0)
        config.token_path.parent.mkdir(parents=True, exist_ok=True)
        config.token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("gmail", "v1", credentials=creds)


def search_messages(service: Any, query: str, *, limit: int) -> list[dict[str, Any]]:
    response = service.users().messages().list(userId="me", q=query, maxResults=limit).execute()
    refs = response.get("messages", []) or []
    result = []
    for ref in refs[:limit]:
        result.append(
            service.users()
            .messages()
            .get(userId="me", id=ref["id"], format="full")
            .execute()
        )
    return result


def parse_export_message(message: dict[str, Any]) -> ExportMessage:
    headers = _headers(message)
    bodies = list(extract_message_bodies(message.get("payload") or {}))
    links = extract_download_links("\n".join(bodies))
    if not links:
        raise ExportLinkNotFoundError(f"No download link found in Gmail message {message.get('id')}.")
    url = choose_download_link(links)
    return ExportMessage(
        message_id=str(message.get("id") or ""),
        thread_id=str(message.get("threadId") or ""),
        subject=headers.get("subject", ""),
        from_address=headers.get("from", ""),
        received_at=_received_at(message),
        download_url=url,
        download_url_hash=hash_text(url),
    )


def extract_message_bodies(payload: dict[str, Any]) -> Iterable[str]:
    mime_type = str(payload.get("mimeType") or "")
    body = payload.get("body") or {}
    data = body.get("data")
    if data and (mime_type.startswith("text/") or not payload.get("parts")):
        yield _decode_body(data)
    for part in payload.get("parts") or []:
        yield from extract_message_bodies(part)


def extract_download_links(text: str) -> list[str]:
    parser = _AnchorParser()
    parser.feed(text)
    candidates = []
    for anchor_text, href in parser.links:
        if href and _link_score(anchor_text, href) > 0:
            candidates.append(_canonical_url(href))
    for match in re.findall(r"https?://[^\s\"'<>]+", text):
        if _link_score("", match) > 0:
            candidates.append(_canonical_url(match))
    return _unique(candidates)


def choose_download_link(links: list[str]) -> str:
    if not links:
        raise ExportLinkNotFoundError("No download link candidates found.")
    return max(links, key=lambda url: _link_score("", url))


def planned_zip_path(download_dir: Path, message: ExportMessage) -> Path:
    received = _safe_datetime_token(message.received_at)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", message.message_id) or "message"
    return download_dir / f"chatgpt_export_{received}_{safe_id}.zip"


def extract_export_zip(zip_path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            dest = target_dir / member.filename
            if not _is_relative_to(dest.resolve(), target_dir.resolve()):
                raise GmailExportError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(target_dir)
    return target_dir


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ExportManifest:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.records = list(data.get("records", []))

    def has_record(self, message_id: str, url_hash: str) -> bool:
        return any(
            item.get("message_id") == message_id or item.get("download_url_hash") == url_hash
            for item in self.records
        )

    def record(
        self,
        message: ExportMessage,
        *,
        zip_path: Path,
        sha256: str,
        suggested_filename: str = "",
        extracted_dir: Path | None = None,
        download_strategy: str = "manual",
        registered_from: Path | None = None,
    ) -> None:
        self.records.append(
            {
                "message_id": message.message_id,
                "thread_id": message.thread_id,
                "subject": message.subject,
                "from": message.from_address,
                "received_at": message.received_at,
                "download_url_hash": message.download_url_hash,
                "zip_path": str(zip_path),
                "sha256": sha256,
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "status": "downloaded",
                "download_strategy": download_strategy,
                "suggested_filename": suggested_filename,
                "extracted_dir": str(extracted_dir) if extracted_dir else "",
                "registered_from": str(registered_from) if registered_from else "",
            }
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"records": self.records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attr_map = {key.lower(): value or "" for key, value in attrs}
        self._href = attr_map.get("href", "")
        self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((" ".join(self._text).strip(), self._href))
            self._href = None
            self._text = []


def _headers(message: dict[str, Any]) -> dict[str, str]:
    headers = {}
    for item in (message.get("payload") or {}).get("headers") or []:
        headers[str(item.get("name") or "").lower()] = str(item.get("value") or "")
    return headers


def _received_at(message: dict[str, Any]) -> str:
    raw = message.get("internalDate")
    if raw:
        return datetime.fromtimestamp(int(raw) / 1000, tz=timezone.utc).isoformat()
    return datetime.now(timezone.utc).isoformat()


def _decode_body(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _canonical_url(url: str) -> str:
    cleaned = unquote(url.strip())
    parsed = urlparse(cleaned)
    params = parse_qs(parsed.query)
    for key in ("url", "u", "q", "redirect", "target"):
        value = params.get(key, [""])[0]
        if value.startswith("http"):
            return unquote(value)
    return cleaned


def _link_score(text: str, url: str) -> int:
    haystack = f"{text} {url}".lower()
    score = 0
    if "download data export" in haystack:
        score += 100
    if "data export" in haystack:
        score += 40
    if "download" in haystack:
        score += 20
    if "chatgpt" in haystack or "openai" in haystack:
        score += 15
    if "export" in haystack:
        score += 10
    return score


def _safe_datetime_token(value: str) -> str:
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        dt = datetime.now(timezone.utc)
    return dt.strftime("%Y%m%d_%H%M%S")


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base_dir / path


def _unique(values: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False

from __future__ import annotations

import base64
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

from secondbrain_agent.gmail_export import (
    ExportManifest,
    build_gmail_query,
    config_from_mapping,
    extract_download_links,
    extract_export_zip,
    fetch_latest_export,
    open_export_link,
    parse_export_message,
    register_downloaded_zip,
)


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def test_parse_export_message_extracts_download_data_export_link():
    html = '<html><a href="https://chatgpt.com/backend-api/export/download/abc">Download data export</a></html>'
    message = {
        "id": "msg-1",
        "threadId": "thread-1",
        "internalDate": "1760000000000",
        "payload": {
            "headers": [
                {"name": "Subject", "value": "ChatGPT - Your data export is ready"},
                {"name": "From", "value": "noreply@openai.com"},
            ],
            "mimeType": "text/html",
            "body": {"data": _b64(html)},
        },
    }

    parsed = parse_export_message(message)

    assert parsed.message_id == "msg-1"
    assert parsed.thread_id == "thread-1"
    assert parsed.subject == "ChatGPT - Your data export is ready"
    assert parsed.download_url == "https://chatgpt.com/backend-api/export/download/abc"
    assert len(parsed.download_url_hash) == 64


def test_extract_download_links_unwraps_google_redirect():
    url = "https://www.google.com/url?q=https%3A%2F%2Fchatgpt.com%2Fbackend-api%2Fexport%2Fdownload%2Fabc"
    html = f'<a href="{url}">Download data export</a>'

    links = extract_download_links(html)

    assert links == ["https://chatgpt.com/backend-api/export/download/abc"]


def test_manifest_records_without_storing_raw_download_url(tmp_path: Path):
    message = parse_export_message(
        {
            "id": "msg-2",
            "threadId": "thread-2",
            "payload": {
                "headers": [],
                "mimeType": "text/plain",
                "body": {"data": _b64("Download data export https://chatgpt.com/export/download/def")},
            },
        }
    )
    manifest = ExportManifest(tmp_path / ".manifest.json")

    manifest.record(
        message,
        zip_path=tmp_path / "export.zip",
        sha256="abc123",
        suggested_filename="export.zip",
        download_strategy="manual",
        registered_from=tmp_path / "Downloads" / "export.zip",
    )
    manifest.save()

    raw = json.loads((tmp_path / ".manifest.json").read_text(encoding="utf-8"))
    record = raw["records"][0]
    assert record["message_id"] == "msg-2"
    assert record["download_url_hash"] == message.download_url_hash
    assert "download_url" not in record
    assert record["download_strategy"] == "manual"
    assert manifest.has_record("msg-2", message.download_url_hash)


def test_config_resolves_paths_relative_to_config_dir(tmp_path: Path):
    cfg = {
        "credentials_path": "./secrets/client.json",
        "token_path": "./secrets/token.json",
        "download_dir": "./imports/chatgpt_exports",
        "user_download": {
            "downloads_dir": "./Downloads",
            "open_command": "xdg-open",
        },
    }

    parsed = config_from_mapping(cfg, base_dir=tmp_path)

    assert parsed.credentials_path == tmp_path / "secrets" / "client.json"
    assert parsed.token_path == tmp_path / "secrets" / "token.json"
    assert parsed.download_dir == tmp_path / "imports" / "chatgpt_exports"
    assert parsed.user_download.downloads_dir == tmp_path / "Downloads"
    assert parsed.user_download.open_command == "xdg-open"


def test_build_gmail_query_uses_subject_and_window(tmp_path: Path):
    cfg = config_from_mapping(
        {"query": {"subject": "ChatGPT - Your data export is ready", "from_addresses": ["noreply@openai.com"]}},
        base_dir=tmp_path,
    )

    query = build_gmail_query(cfg, newer_than_days=7)

    assert 'subject:"ChatGPT - Your data export is ready"' in query
    assert "newer_than:7d" in query
    assert "from:noreply@openai.com" in query


def test_extract_export_zip_rejects_path_traversal(tmp_path: Path):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../evil.txt", "bad")

    try:
        extract_export_zip(zip_path, tmp_path / "out")
    except Exception as exc:
        assert "Unsafe zip member" in str(exc)
    else:
        raise AssertionError("expected unsafe zip member rejection")


def test_fetch_latest_export_requests_user_download_without_downloading(tmp_path: Path):
    cfg = config_from_mapping({"download_dir": "./exports", "auto_extract": False}, base_dir=tmp_path)
    message = _gmail_message("msg-3", '<a href="https://chatgpt.com/export/download/abc">Download data export</a>')
    service = _FakeGmailService([message])

    result = fetch_latest_export(cfg, service=service)

    assert result.status == "download_required"
    assert result.user_action_required == "download_chatgpt_export"
    assert result.message is not None
    assert result.message.message_id == "msg-3"
    assert not result.planned_path.exists()
    assert not cfg.manifest_path.exists()


def test_open_export_link_uses_configured_command(tmp_path: Path):
    cfg = config_from_mapping({"user_download": {"open_command": "open-browser"}}, base_dir=tmp_path)
    message = parse_export_message(_gmail_message("msg-4", "Download data export https://chatgpt.com/export/download/open"))

    with patch("secondbrain_agent.gmail_export.subprocess.Popen") as popen:
      open_export_link(cfg, message)

    popen.assert_called_once()
    assert popen.call_args.args[0] == ["open-browser", "https://chatgpt.com/export/download/open"]


def test_register_downloaded_zip_copies_file_and_records_manifest(tmp_path: Path):
    cfg = config_from_mapping(
        {
            "download_dir": "./exports",
            "extract_dir": "./exports/extracted",
            "manifest_path": "./exports/.manifest.json",
            "auto_extract": True,
        },
        base_dir=tmp_path,
    )
    source = tmp_path / "Downloads" / "chatgpt-export.zip"
    source.parent.mkdir()
    with zipfile.ZipFile(source, "w") as zf:
        zf.writestr("conversations.json", "[]")
    message = parse_export_message(_gmail_message("msg-5", "Download data export https://chatgpt.com/export/download/register"))

    result = register_downloaded_zip(cfg, source, message)

    assert result.status == "registered"
    assert result.downloaded_path is not None
    assert result.downloaded_path.exists()
    assert result.downloaded_path.parent == tmp_path / "exports"
    assert result.extracted_dir is not None
    assert (result.extracted_dir / "conversations.json").exists()
    manifest = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
    record = manifest["records"][0]
    assert record["message_id"] == "msg-5"
    assert record["download_strategy"] == "manual"
    assert record["registered_from"] == str(source)
    assert "download_url" not in record


def test_register_downloaded_zip_dry_run_does_not_write(tmp_path: Path):
    cfg = config_from_mapping({"download_dir": "./exports", "auto_extract": False}, base_dir=tmp_path)
    source = tmp_path / "chatgpt-export.zip"
    with zipfile.ZipFile(source, "w") as zf:
        zf.writestr("conversations.json", "[]")
    message = parse_export_message(_gmail_message("msg-6", "Download data export https://chatgpt.com/export/download/dry"))

    result = register_downloaded_zip(cfg, source, message, dry_run=True)

    assert result.status == "would_register"
    assert not result.planned_path.exists()
    assert not cfg.manifest_path.exists()


def _gmail_message(message_id: str, body: str) -> dict:
    return {
        "id": message_id,
        "threadId": f"thread-{message_id}",
        "internalDate": "1760000000000",
        "payload": {
            "headers": [
                {"name": "Subject", "value": "ChatGPT - Your data export is ready"},
                {"name": "From", "value": "noreply@openai.com"},
            ],
            "mimeType": "text/html",
            "body": {"data": _b64(body)},
        },
    }


class _FakeGmailService:
    def __init__(self, messages: list[dict]) -> None:
        self._messages = messages
        self._selected_id = ""

    def users(self):
        return self

    def messages(self):
        return self

    def list(self, **kwargs):
        return self

    def get(self, **kwargs):
        self._selected_id = kwargs["id"]
        return self

    def execute(self):
        if self._selected_id:
            selected = self._selected_id
            self._selected_id = ""
            return next(item for item in self._messages if item["id"] == selected)
        return {"messages": [{"id": item["id"]} for item in self._messages]}

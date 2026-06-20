"""Tests for normalized conversation schema."""

import json
from datetime import datetime, timezone

import pytest

from secondbrain_agent.models import Conversation, Message


TS = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


def make_message(role="user", content="hello"):
    return Message(role=role, content=content, created_at=TS)


def make_conversation():
    return Conversation(
        source="chatgpt",
        source_id="abc123",
        title="Test Convo",
        created_at=TS,
        messages=[
            Message(role="user", content="hi", created_at=TS),
            Message(role="assistant", content="hello!", created_at=TS),
        ],
    )


class TestMessage:
    def test_fields(self):
        m = make_message()
        assert m.role == "user"
        assert m.content == "hello"
        assert m.created_at == TS

    def test_to_dict(self):
        m = make_message()
        d = m.to_dict()
        assert d["role"] == "user"
        assert d["content"] == "hello"
        assert d["created_at"] == TS.isoformat()

    def test_from_dict_roundtrip(self):
        m = make_message()
        restored = Message.from_dict(m.to_dict())
        assert restored.role == m.role
        assert restored.content == m.content
        assert restored.created_at == m.created_at

    def test_from_dict_with_datetime_object(self):
        d = {"role": "user", "content": "hi", "created_at": TS}
        m = Message.from_dict(d)
        assert m.created_at == TS


class TestConversation:
    def test_fields(self):
        c = make_conversation()
        assert c.source == "chatgpt"
        assert c.source_id == "abc123"
        assert c.title == "Test Convo"
        assert c.created_at == TS
        assert len(c.messages) == 2

    def test_to_dict(self):
        c = make_conversation()
        d = c.to_dict()
        assert d["source"] == "chatgpt"
        assert d["source_id"] == "abc123"
        assert d["title"] == "Test Convo"
        assert d["created_at"] == TS.isoformat()
        assert len(d["messages"]) == 2
        assert d["messages"][0]["role"] == "user"
        assert d["messages"][1]["role"] == "assistant"

    def test_from_dict_roundtrip(self):
        c = make_conversation()
        restored = Conversation.from_dict(c.to_dict())
        assert restored.source == c.source
        assert restored.source_id == c.source_id
        assert restored.title == c.title
        assert restored.created_at == c.created_at
        assert len(restored.messages) == 2
        assert restored.messages[0].role == "user"
        assert restored.messages[1].role == "assistant"

    def test_to_json_is_valid_json(self):
        c = make_conversation()
        text = c.to_json()
        parsed = json.loads(text)
        assert parsed["source"] == "chatgpt"

    def test_from_json_roundtrip(self):
        c = make_conversation()
        restored = Conversation.from_json(c.to_json())
        assert restored.source == c.source
        assert restored.source_id == c.source_id
        assert len(restored.messages) == 2

    def test_empty_messages_default(self):
        c = Conversation(
            source="manual",
            source_id="x",
            title="Empty",
            created_at=TS,
        )
        assert c.messages == []

"""LLM provider abstraction.

Callers depend only on LLMProvider; swap implementations without changing call sites.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from urllib import request


ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Send prompt to the LLM and return the text response."""


class OpenAIProvider(LLMProvider):
    """OpenAI chat-completion provider (lazy-initializes the client)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_output_tokens: int,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._client = None

    def complete(self, prompt: str) -> str:
        if self._client is None:
            import openai  # noqa: PLC0415
            self._client = openai.OpenAI(api_key=self._api_key)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self._max_output_tokens,
        )
        return response.choices[0].message.content


class OpenAICompatibleProvider(LLMProvider):
    """Remote OpenAI-compatible chat-completions provider."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None,
        temperature: float | None,
        timeout_seconds: int,
        max_output_tokens: int,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._max_output_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        return str(message.get("content", ""))


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API provider."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: int,
        max_output_tokens: int,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "max_tokens": self._max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            ANTHROPIC_MESSAGES_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        parts = data.get("content", [])
        texts = []
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
        return "\n".join(texts)


class OllamaProvider(LLMProvider):
    """Ollama /api/generate provider for local models."""

    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float,
        num_ctx: int,
        timeout_seconds: int,
        max_output_tokens: int,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_ctx": self._num_ctx,
                "num_predict": self._max_output_tokens,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self._base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self._timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        return str(data.get("response", ""))

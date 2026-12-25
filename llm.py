"""One small model-client module, so switching providers is a one-file change.

Both clients expose the same method:

    client.chat(messages, tools) -> {"content": str, "tool_calls": [ {...}, ... ]}

where every tool call is {"id", "name", "arguments"} and "arguments" is the
raw JSON string the model produced. agent.py knows nothing else about models.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import config

logger = logging.getLogger(__name__)


class ModelError(RuntimeError):
    """Raised when the model cannot be reached or returns nothing usable."""


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _normalise_tool_call(call: Any) -> dict:
    """Accept an SDK object or a plain dict and return one flat dict."""
    if isinstance(call, dict):
        function = call.get("function") or {}
        return {
            "id": _as_text(call.get("id")),
            "name": _as_text(function.get("name")),
            "arguments": function.get("arguments") or "{}",
        }
    function = getattr(call, "function", None)
    return {
        "id": _as_text(getattr(call, "id", "")),
        "name": _as_text(getattr(function, "name", "")),
        "arguments": getattr(function, "arguments", None) or "{}",
    }


class HFChatClient:
    """huggingface_hub.InferenceClient. The default inside Hugging Face Spaces."""

    name = "huggingface_hub.InferenceClient"

    def __init__(self, model_id: str, token: str | None):
        from huggingface_hub import InferenceClient  # imported here so import stays cheap

        self.model_id = model_id
        self._client = InferenceClient(model=model_id, token=token or None)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            response = self._client.chat_completion(**kwargs)
        except Exception as exc:  # network, auth, model not found, ...
            raise ModelError(f"the model call failed: {type(exc).__name__}: {exc}") from exc

        try:
            message = response.choices[0].message
        except (AttributeError, IndexError, TypeError):
            # Some deployments return a plain dict.
            if isinstance(response, dict):
                message = (response.get("choices") or [{}])[0].get("message", {})
            else:
                raise ModelError("the model returned an unexpected response shape")

        if isinstance(message, dict):
            content = _as_text(message.get("content"))
            raw_calls = message.get("tool_calls") or []
        else:
            content = _as_text(getattr(message, "content", ""))
            raw_calls = getattr(message, "tool_calls", None) or []

        return {"content": content, "tool_calls": [_normalise_tool_call(c) for c in raw_calls]}


class OpenAIChatClient:
    """Any OpenAI-compatible endpoint: OpenAI, Groq, Together, Ollama, vLLM."""

    name = "openai.OpenAI"

    def __init__(self, model_id: str, api_key: str, base_url: str | None = None):
        from openai import OpenAI

        self.model_id = model_id
        self._client = OpenAI(api_key=api_key, base_url=base_url or None)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": config.MAX_TOKENS,
            "temperature": config.TEMPERATURE,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise ModelError(f"the model call failed: {type(exc).__name__}: {exc}") from exc

        message = response.choices[0].message
        return {
            "content": _as_text(getattr(message, "content", "")),
            "tool_calls": [_normalise_tool_call(c) for c in (getattr(message, "tool_calls", None) or [])],
        }


class UnconfiguredClient:
    """Keeps the app importable with no keys, and explains the fix at call time."""

    name = "unconfigured"

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        raise ModelError(
            "No model credentials found. Set HF_TOKEN (Hugging Face) or "
            "OPENAI_API_KEY (OpenAI-compatible) in the environment or in the "
            "Space's Secrets, then restart the app."
        )


def _pick_backend() -> str:
    if config.MODEL_BACKEND in {"hf", "huggingface", "huggingface_hub"}:
        return "hf"
    if config.MODEL_BACKEND in {"openai", "openai-compatible", "compatible"}:
        return "openai"
    if config.OPENAI_API_KEY:
        return "openai"
    if config.HF_TOKEN:
        return "hf"
    return "none"


def build_client():
    """Create the client the environment asks for."""
    backend = _pick_backend()
    if backend == "openai":
        logger.info("model client: OpenAI-compatible (%s)", config.OPENAI_MODEL)
        return OpenAIChatClient(config.OPENAI_MODEL, config.OPENAI_API_KEY, config.OPENAI_BASE_URL)
    if backend == "hf":
        logger.info("model client: Hugging Face InferenceClient (%s)", config.HF_MODEL_ID)
        return HFChatClient(config.HF_MODEL_ID, config.HF_TOKEN)
    logger.warning("no model credentials set; the app will start but cannot answer")
    return UnconfiguredClient()


_client = None


def get_client():
    """Lazily built singleton, so importing agent.py never needs credentials."""
    global _client
    if _client is None:
        _client = build_client()
    return _client


def reset_client() -> None:
    """Drop the cached client (used by tests and by app reloads)."""
    global _client
    _client = None


def assistant_message(response: dict) -> dict:
    """Turn a normalised response into the message we append to the transcript."""
    message: dict[str, Any] = {"role": "assistant", "content": response.get("content") or ""}
    tool_calls = response.get("tool_calls") or []
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in tool_calls
        ]
    return message


def describe() -> str:
    """Short description for logs and for the app's footer."""
    return get_client().name

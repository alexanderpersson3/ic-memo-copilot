"""Tests for the provider abstraction (llm.py).

Hermetic — no real Anthropic or OpenAI calls. We inject MagicMock SDK
clients and assert the right shape of arguments flows into each provider's
underlying call.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ic_memo_copilot.llm import (
    AnthropicChatClient,
    ChatResponse,
    DeepSeekChatClient,
    default_model,
    detect_provider,
)


# ---------------------------------------------------------------------------
# AnthropicChatClient
# ---------------------------------------------------------------------------


def _fake_anthropic_response(text: str = "ok") -> SimpleNamespace:
    text_block = SimpleNamespace(type="text", text=text)
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=80,
        cache_creation_input_tokens=20,
    )
    return SimpleNamespace(content=[text_block], usage=usage, stop_reason="end_turn")


def test_anthropic_client_sets_cache_control_on_cached_context():
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response("hello")
    client = AnthropicChatClient(sdk, model="claude-test")

    resp = client.complete(
        system_instructions="You are an auditor.",
        cached_context="Filing chunks here.",
        user="audit this",
        max_tokens=1000,
        json_mode=True,
    )

    call_kwargs = sdk.messages.create.call_args.kwargs
    system = call_kwargs["system"]
    # System is a list of two blocks: instructions (uncached) + cached context (cached)
    assert len(system) == 2
    assert system[0] == {"type": "text", "text": "You are an auditor."}
    assert system[1]["type"] == "text"
    assert system[1]["text"] == "Filing chunks here."
    assert system[1]["cache_control"] == {"type": "ephemeral"}
    # User message goes through the messages array
    assert call_kwargs["messages"] == [{"role": "user", "content": "audit this"}]

    # Response is normalized
    assert resp.text == "hello"
    assert resp.input_tokens == 100
    assert resp.cache_read_tokens == 80
    assert resp.cache_write_tokens == 20


def test_anthropic_client_omits_cached_block_when_context_empty():
    sdk = MagicMock()
    sdk.messages.create.return_value = _fake_anthropic_response()
    client = AnthropicChatClient(sdk, model="claude-test")
    client.complete(
        system_instructions="instructions",
        cached_context="",
        user="user",
        max_tokens=500,
    )
    system = sdk.messages.create.call_args.kwargs["system"]
    assert len(system) == 1
    assert "cache_control" not in system[0]


# ---------------------------------------------------------------------------
# DeepSeekChatClient
# ---------------------------------------------------------------------------


def _fake_deepseek_response(text: str = "ok") -> SimpleNamespace:
    message = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=60,
        prompt_cache_hit_tokens=100,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def test_deepseek_client_concatenates_system_and_context_into_one_message():
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = _fake_deepseek_response("hi")
    client = DeepSeekChatClient(sdk, model="deepseek-chat")

    resp = client.complete(
        system_instructions="You are an auditor.",
        cached_context="Filing chunks here.",
        user="audit this",
        max_tokens=1000,
        json_mode=True,
    )

    call_kwargs = sdk.chat.completions.create.call_args.kwargs
    messages = call_kwargs["messages"]
    assert messages[0]["role"] == "system"
    # Instructions and cached_context are joined into a single string —
    # DeepSeek's prefix cache hits when the same string appears across calls
    assert "You are an auditor." in messages[0]["content"]
    assert "Filing chunks here." in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "audit this"}

    # JSON mode is server-enforced
    assert call_kwargs["response_format"] == {"type": "json_object"}

    # Response is normalized
    assert resp.text == "hi"
    assert resp.input_tokens == 120
    assert resp.output_tokens == 60
    assert resp.cache_read_tokens == 100


def test_deepseek_client_skips_response_format_when_json_mode_off():
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = _fake_deepseek_response()
    client = DeepSeekChatClient(sdk, model="deepseek-chat")
    client.complete(
        system_instructions="hi", cached_context="", user="x", max_tokens=100, json_mode=False
    )
    call_kwargs = sdk.chat.completions.create.call_args.kwargs
    assert "response_format" not in call_kwargs


def test_deepseek_client_handles_empty_choices():
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = SimpleNamespace(choices=[], usage=None)
    client = DeepSeekChatClient(sdk, model="deepseek-chat")
    resp = client.complete(
        system_instructions="hi", cached_context="", user="x", max_tokens=100
    )
    assert resp.text == ""


# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------


def test_detect_provider_prefers_deepseek_when_both_keys_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-x")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-x")
    monkeypatch.delenv("IC_MEMO_PROVIDER", raising=False)
    assert detect_provider() == "deepseek"


def test_detect_provider_picks_anthropic_when_only_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-x")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("IC_MEMO_PROVIDER", raising=False)
    assert detect_provider() == "anthropic"


def test_detect_provider_respects_force_override(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-x")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-x")
    monkeypatch.setenv("IC_MEMO_PROVIDER", "anthropic")
    assert detect_provider() == "anthropic"


def test_detect_provider_raises_when_no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("IC_MEMO_PROVIDER", raising=False)
    with pytest.raises(RuntimeError, match="No LLM provider key"):
        detect_provider()


def test_default_model_anthropic_drafter(monkeypatch):
    monkeypatch.delenv("IC_MEMO_DRAFTER_MODEL", raising=False)
    assert default_model("anthropic", "drafter").startswith("claude-")


def test_default_model_deepseek_auditor(monkeypatch):
    monkeypatch.delenv("IC_MEMO_AUDITOR_MODEL", raising=False)
    assert default_model("deepseek", "auditor") == "deepseek-chat"


def test_default_model_respects_env_override(monkeypatch):
    monkeypatch.setenv("IC_MEMO_DRAFTER_MODEL", "deepseek-reasoner")
    assert default_model("deepseek", "drafter") == "deepseek-reasoner"

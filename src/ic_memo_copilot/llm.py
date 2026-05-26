"""LLM provider abstraction.

The drafter and auditor don't care which provider executes a chat completion.
They want: send a system instruction + a (potentially large, reused) context
block + a user message; get back parsed text and token-usage stats.

Two providers ship with the package:

* :class:`AnthropicChatClient` — uses the Anthropic SDK. Cache-aware: the
  ``cached_context`` block gets ``cache_control={"type": "ephemeral"}``, so
  back-to-back calls (drafter then auditor) cost ~10% of the second call's
  input tokens.
* :class:`DeepSeekChatClient` — uses the OpenAI SDK against
  ``https://api.deepseek.com``. DeepSeek caches matching prefixes
  automatically (no opt-in), so the equivalent effect happens implicitly
  if instructions + cached_context are sent identically twice. JSON mode
  is hard-enforced server-side via ``response_format``.

The factory :func:`make_chat_client` picks the provider from env vars.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional, Protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalized response shape
# ---------------------------------------------------------------------------


@dataclass
class ChatResponse:
    """Provider-agnostic result of one chat completion."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Protocol all providers implement
# ---------------------------------------------------------------------------


class ChatClient(Protocol):
    """All providers expose the same .complete() surface."""

    model: str

    def complete(
        self,
        *,
        system_instructions: str,
        cached_context: str,
        user: str,
        max_tokens: int,
        json_mode: bool = False,
    ) -> ChatResponse:
        ...


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------


class AnthropicChatClient:
    """Wraps ``anthropic.Anthropic`` with the unified .complete() interface.

    The cached_context block carries ``cache_control: ephemeral``, so a
    second call within ~5 minutes that sends the same block reads from
    cache at ~10% of base input price.

    Anthropic doesn't have a server-enforced JSON mode like OpenAI; the
    ``json_mode`` flag is a hint that gets reinforced via prompting
    (the caller's user prompt already specifies the JSON schema).
    """

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def complete(
        self,
        *,
        system_instructions: str,
        cached_context: str,
        user: str,
        max_tokens: int,
        json_mode: bool = False,
    ) -> ChatResponse:
        system_blocks: list[dict] = [{"type": "text", "text": system_instructions}]
        if cached_context:
            system_blocks.append(
                {
                    "type": "text",
                    "text": cached_context,
                    "cache_control": {"type": "ephemeral"},
                }
            )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_blocks,
            messages=[{"role": "user", "content": user}],
        )

        text_blocks = [b for b in response.content if getattr(b, "type", None) == "text"]
        text = "".join(b.text for b in text_blocks) if text_blocks else ""

        usage = getattr(response, "usage", None)
        return ChatResponse(
            text=text,
            model=self.model,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
            extras={"stop_reason": getattr(response, "stop_reason", None)},
        )


# ---------------------------------------------------------------------------
# DeepSeek provider (OpenAI-compatible API)
# ---------------------------------------------------------------------------


DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class DeepSeekChatClient:
    """Wraps the OpenAI SDK against DeepSeek's OpenAI-compatible endpoint.

    DeepSeek caches matching prefixes automatically — no ``cache_control``.
    Sending the same (instructions + cached_context) twice in a short
    window yields ``prompt_cache_hit_tokens`` on the second call.

    JSON mode is server-enforced when ``json_mode=True``: the model can
    only output valid JSON, which removes the need for codefence-stripping
    fallbacks. DeepSeek requires the literal word "json" to appear in the
    prompt — both our drafter and auditor prompts satisfy that already.
    """

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def complete(
        self,
        *,
        system_instructions: str,
        cached_context: str,
        user: str,
        max_tokens: int,
        json_mode: bool = False,
    ) -> ChatResponse:
        # Concatenate instructions + cached_context as ONE system message so
        # DeepSeek's prefix cache sees an identical prefix across draft/audit.
        system_content = system_instructions
        if cached_context:
            system_content = f"{system_instructions}\n\n{cached_context}"

        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": user},
            ],
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**kwargs)

        text = ""
        if response.choices:
            text = response.choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        # DeepSeek exposes prompt_cache_hit_tokens / prompt_cache_miss_tokens
        cache_read = 0
        if usage is not None:
            cache_read = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)

        return ChatResponse(
            text=text,
            model=self.model,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=0,  # DeepSeek doesn't bill cache writes separately
            extras={"finish_reason": response.choices[0].finish_reason if response.choices else None},
        )


# ---------------------------------------------------------------------------
# Factory: pick the right provider from env
# ---------------------------------------------------------------------------


# Per-provider model defaults — used when caller passes model=None
DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "anthropic": {
        "drafter": "claude-sonnet-4-6",
        "auditor": "claude-haiku-4-5-20251001",
    },
    "deepseek": {
        "drafter": "deepseek-chat",
        "auditor": "deepseek-chat",
    },
}


def detect_provider() -> str:
    """Pick a provider based on which API key is in the environment.

    DeepSeek wins ties because it's the cheaper provider — if someone has
    both keys set, the demo run defaults to the cheaper one. Override
    with ``IC_MEMO_PROVIDER=anthropic`` to force.
    """
    forced = os.environ.get("IC_MEMO_PROVIDER", "").strip().lower()
    if forced in {"anthropic", "deepseek"}:
        return forced
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError(
        "No LLM provider key in environment. Set DEEPSEEK_API_KEY or "
        "ANTHROPIC_API_KEY, or force one via IC_MEMO_PROVIDER."
    )


def make_chat_client(provider: str, model: str) -> ChatClient:
    """Construct a ChatClient for ``provider`` configured to use ``model``."""
    if provider == "anthropic":
        import anthropic  # local import: optional dep at runtime
        client = anthropic.Anthropic()
        return AnthropicChatClient(client, model=model)
    if provider == "deepseek":
        from openai import OpenAI  # local import: optional dep at runtime
        client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=DEEPSEEK_BASE_URL,
        )
        return DeepSeekChatClient(client, model=model)
    raise ValueError(f"Unknown provider {provider!r}")


def default_model(provider: str, role: str) -> str:
    """Return the env-overridable default model for (provider, role).

    Env overrides:
      IC_MEMO_DRAFTER_MODEL  IC_MEMO_AUDITOR_MODEL
    """
    env_key = f"IC_MEMO_{role.upper()}_MODEL"
    explicit = os.environ.get(env_key, "").strip()
    if explicit:
        return explicit
    return DEFAULT_MODELS[provider][role]

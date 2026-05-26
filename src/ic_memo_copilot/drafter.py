"""LLM drafter — produces a structured Memo from a Filing + relevant chunks.

The drafter is one ChatClient.complete() call. The chunks ride as the
``cached_context`` (Anthropic: ``cache_control: ephemeral``; DeepSeek:
automatic prefix caching), so the auditor that runs next sees a cache hit.
"""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from .chunking import Chunk
from .edgar import Filing
from .llm import ChatClient
from .prompts import (
    DEFAULT_MEMO_SECTIONS,
    DRAFTER_SYSTEM_INSTRUCTIONS,
    build_drafter_user_prompt,
    format_chunks_for_prompt,
)
from .schema import Memo

logger = logging.getLogger(__name__)


DEFAULT_MAX_TOKENS = 8000


class DrafterError(RuntimeError):
    """The drafter call failed or returned something we couldn't parse."""


def _strip_codefences(text: str) -> str:
    """Defensive: some models wrap JSON in ```json fences despite instructions."""
    fence = re.match(r"^\s*```(?:json)?\s*\n(.*)\n```\s*$", text, re.DOTALL)
    return fence.group(1) if fence else text.strip()


def _parse_memo_json(text: str) -> Memo:
    cleaned = _strip_codefences(text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise DrafterError(
            f"Drafter returned non-JSON output (first 400 chars): {cleaned[:400]!r}"
        ) from exc
    try:
        return Memo.model_validate(payload)
    except Exception as exc:
        raise DrafterError(
            f"Drafter JSON didn't conform to Memo schema: {exc}"
        ) from exc


class Drafter:
    """Wraps one ChatClient.complete() into a typed Memo factory."""

    def __init__(self, chat_client: ChatClient, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.chat_client = chat_client
        self.max_tokens = max_tokens

    @property
    def model(self) -> str:
        return self.chat_client.model

    def draft(
        self,
        filing: Filing,
        company_name: str,
        ticker: str,
        chunks: List[Chunk],
        sections: List[str] | None = None,
    ) -> Memo:
        """Draft a memo for ``filing`` using only the provided ``chunks``."""
        sections = sections or DEFAULT_MEMO_SECTIONS

        cached_context = "Filing context (one block per 10-K Item):\n\n" + format_chunks_for_prompt(chunks)
        user_prompt = build_drafter_user_prompt(
            ticker=ticker,
            company_name=company_name,
            filing_form=filing.form,
            filing_date=filing.filing_date,
            report_period=filing.report_date,
            sections=sections,
        )

        response = self.chat_client.complete(
            system_instructions=DRAFTER_SYSTEM_INSTRUCTIONS,
            cached_context=cached_context,
            user=user_prompt,
            max_tokens=self.max_tokens,
            json_mode=True,
        )

        logger.info(
            "drafter[%s]: input=%s cache_read=%s cache_write=%s output=%s",
            response.model,
            response.input_tokens,
            response.cache_read_tokens,
            response.cache_write_tokens,
            response.output_tokens,
        )

        if not response.text:
            raise DrafterError(f"Drafter returned empty text (extras={response.extras})")

        return _parse_memo_json(response.text)

"""LLM drafter — produces a structured Memo from a Filing + relevant chunks.

The drafter is one API call: the chunks go in the system message (with
``cache_control`` so the auditor can reuse the same context cheaply), the
draft instructions go in the user message, and the model returns a single
JSON object that maps onto :class:`~ic_memo_copilot.schema.Memo`.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import List, Optional

from .chunking import Chunk
from .edgar import Filing
from .prompts import (
    DEFAULT_MEMO_SECTIONS,
    DRAFTER_SYSTEM_INSTRUCTIONS,
    build_drafter_user_prompt,
    format_chunks_for_prompt,
)
from .schema import Memo

logger = logging.getLogger(__name__)


DEFAULT_DRAFTER_MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_TOKENS = 8000


class DrafterError(RuntimeError):
    """The drafter call failed or returned something we couldn't parse."""


def _strip_codefences(text: str) -> str:
    """Models sometimes wrap JSON in ```json fences despite being told not to."""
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
    """Wraps one Anthropic call into a typed Memo factory.

    Inject ``client`` for tests. ``model`` defaults to Sonnet 4.6; can be
    overridden via the ``IC_MEMO_DRAFTER_MODEL`` env var.
    """

    def __init__(self, client, model: Optional[str] = None, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.client = client
        self.model = model or os.environ.get("IC_MEMO_DRAFTER_MODEL", DEFAULT_DRAFTER_MODEL)
        self.max_tokens = max_tokens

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

        system_blocks = [
            {"type": "text", "text": DRAFTER_SYSTEM_INSTRUCTIONS},
            {
                "type": "text",
                # Chunks are large and reused by the auditor; cache them.
                "text": "Filing context (one block per 10-K Item):\n\n"
                + format_chunks_for_prompt(chunks),
                "cache_control": {"type": "ephemeral"},
            },
        ]

        user_prompt = build_drafter_user_prompt(
            ticker=ticker,
            company_name=company_name,
            filing_form=filing.form,
            filing_date=filing.filing_date,
            report_period=filing.report_date,
            sections=sections,
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_blocks,
            messages=[{"role": "user", "content": user_prompt}],
        )

        # Log cache usage so we can verify the system block actually cached.
        usage = getattr(response, "usage", None)
        if usage is not None:
            logger.info(
                "drafter usage: input=%s cache_read=%s cache_write=%s output=%s",
                getattr(usage, "input_tokens", "?"),
                getattr(usage, "cache_read_input_tokens", "?"),
                getattr(usage, "cache_creation_input_tokens", "?"),
                getattr(usage, "output_tokens", "?"),
            )

        # Pull the text block out of the response and parse.
        text_blocks = [b for b in response.content if getattr(b, "type", None) == "text"]
        if not text_blocks:
            raise DrafterError(
                f"Drafter response contained no text blocks (stop_reason={response.stop_reason})"
            )
        full_text = "".join(b.text for b in text_blocks)
        return _parse_memo_json(full_text)

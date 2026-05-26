"""Claim-audit gate.

Two stages:

1. **Mechanical check** (no LLM): for each claim, fuzzy-verify that the
   ``cite_excerpt`` is actually present in the body of the cited Item.
   Hallucinated quotes get tagged ``unknown`` immediately and never reach
   the LLM. Catches the most common drafter failure mode at zero cost.
2. **Semantic check** (one batched LLM call): for the claims that survive
   the mechanical check, ask the model whether each ``claim.text``
   accurately reflects its ``cite_excerpt``. Uses the same cached chunks
   the drafter saw, so the system prompt is a cache hit.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import List, Optional

from .chunking import Chunk
from .prompts import (
    AUDITOR_SYSTEM_INSTRUCTIONS,
    build_auditor_user_prompt,
    format_chunks_for_prompt,
)
from .schema import AuditSummary, Claim, ClaimAudit, Memo

logger = logging.getLogger(__name__)


DEFAULT_AUDITOR_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_MAX_TOKENS = 4000
FUZZY_MATCH_MIN_RUN = 25  # consecutive chars required for a fuzzy match


class AuditorError(RuntimeError):
    """The auditor call failed or returned something we couldn't parse."""


# ---------------------------------------------------------------------------
# Mechanical pre-check
# ---------------------------------------------------------------------------


_WHITESPACE_RE = re.compile(r"\s+")


def _normalize(s: str) -> str:
    return _WHITESPACE_RE.sub(" ", s).strip().lower()


def excerpt_appears_in(excerpt: str, source: str, min_run: int = FUZZY_MATCH_MIN_RUN) -> bool:
    """Fuzzy substring match.

    Strict ``in`` is too brittle (whitespace, fancy quotes, em-dashes vary
    between SEC HTML and what the LLM quotes). We normalize both sides and
    accept a match if any contiguous ``min_run`` chars of the excerpt
    appear in the source. LLMs that "approximately" quote tend to keep at
    least one long verbatim run.
    """
    norm_excerpt = _normalize(excerpt)
    norm_source = _normalize(source)
    if not norm_excerpt:
        return False
    if norm_excerpt in norm_source:
        return True
    # Fall back to a sliding window of length min_run
    if len(norm_excerpt) < min_run:
        return norm_excerpt in norm_source
    for i in range(0, len(norm_excerpt) - min_run + 1):
        run = norm_excerpt[i : i + min_run]
        if run in norm_source:
            return True
    return False


def mechanical_check(memo: Memo, chunks: List[Chunk]) -> List[Optional[ClaimAudit]]:
    """Return a list, one entry per claim in reading order.

    * ``ClaimAudit(status="unknown", ...)`` if the excerpt doesn't appear
      in the cited Item — claim is rejected without an LLM call.
    * ``None`` if the claim passed the mechanical check and needs semantic
      review by the LLM.
    """
    chunks_by_item = {c.item: c for c in chunks if c.item}
    out: List[Optional[ClaimAudit]] = []
    for claim in _iter_claims(memo):
        cited = chunks_by_item.get(claim.cite_item.upper())
        if cited is None:
            out.append(
                ClaimAudit(
                    claim_text=claim.text,
                    status="unknown",
                    reason=f"cited Item {claim.cite_item!r} not in retrieved context",
                )
            )
            continue
        if not excerpt_appears_in(claim.cite_excerpt, cited.body):
            out.append(
                ClaimAudit(
                    claim_text=claim.text,
                    status="unknown",
                    reason=f"cite_excerpt not found in Item {claim.cite_item}",
                )
            )
            continue
        out.append(None)  # passed mechanical; LLM check needed
    return out


def _iter_claims(memo: Memo) -> List[Claim]:
    return [c for section in memo.sections for c in section.claims]


# ---------------------------------------------------------------------------
# Semantic LLM check
# ---------------------------------------------------------------------------


def _strip_codefences(text: str) -> str:
    m = re.match(r"^\s*```(?:json)?\s*\n(.*)\n```\s*$", text, re.DOTALL)
    return m.group(1) if m else text.strip()


class Auditor:
    def __init__(self, client, model: Optional[str] = None, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.client = client
        self.model = model or os.environ.get("IC_MEMO_AUDITOR_MODEL", DEFAULT_AUDITOR_MODEL)
        self.max_tokens = max_tokens

    def audit(self, memo: Memo, chunks: List[Chunk]) -> List[ClaimAudit]:
        claims = _iter_claims(memo)
        if not claims:
            return []

        pre = mechanical_check(memo, chunks)
        # Claims that need an LLM verdict: indices where pre[i] is None
        pending_indices = [i for i, r in enumerate(pre) if r is None]
        pending_claims = [claims[i] for i in pending_indices]

        llm_audits: List[ClaimAudit] = []
        if pending_claims:
            llm_audits = self._llm_audit(pending_claims, chunks)
            if len(llm_audits) != len(pending_claims):
                raise AuditorError(
                    f"LLM returned {len(llm_audits)} audits for {len(pending_claims)} pending claims"
                )

        # Splice LLM verdicts back into the pre array, preserving claim order.
        out: List[ClaimAudit] = []
        llm_iter = iter(llm_audits)
        for i, r in enumerate(pre):
            out.append(r if r is not None else next(llm_iter))
        return out

    def _llm_audit(self, claims: List[Claim], chunks: List[Chunk]) -> List[ClaimAudit]:
        payload = [
            {"text": c.text, "cite_item": c.cite_item, "cite_excerpt": c.cite_excerpt}
            for c in claims
        ]
        system_blocks = [
            {"type": "text", "text": AUDITOR_SYSTEM_INSTRUCTIONS},
            {
                "type": "text",
                "text": "Filing context (one block per 10-K Item):\n\n"
                + format_chunks_for_prompt(chunks),
                # Cache hit if the drafter just saw the same chunks.
                "cache_control": {"type": "ephemeral"},
            },
        ]
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_blocks,
            messages=[{"role": "user", "content": build_auditor_user_prompt(payload)}],
        )

        usage = getattr(response, "usage", None)
        if usage is not None:
            logger.info(
                "auditor usage: input=%s cache_read=%s cache_write=%s output=%s",
                getattr(usage, "input_tokens", "?"),
                getattr(usage, "cache_read_input_tokens", "?"),
                getattr(usage, "cache_creation_input_tokens", "?"),
                getattr(usage, "output_tokens", "?"),
            )

        text_blocks = [b for b in response.content if getattr(b, "type", None) == "text"]
        if not text_blocks:
            raise AuditorError(
                f"Auditor returned no text blocks (stop_reason={response.stop_reason})"
            )
        raw = _strip_codefences("".join(b.text for b in text_blocks))

        try:
            payload_out = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AuditorError(
                f"Auditor returned non-JSON (first 400 chars): {raw[:400]!r}"
            ) from exc

        audits_raw = payload_out.get("audits")
        if not isinstance(audits_raw, list):
            raise AuditorError(f"Auditor JSON missing 'audits' list (got keys: {list(payload_out)})")

        return [ClaimAudit.model_validate(a) for a in audits_raw]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summarize(audits: List[ClaimAudit]) -> AuditSummary:
    counts = {"fact": 0, "inference": 0, "unknown": 0}
    for a in audits:
        counts[a.status] += 1
    return AuditSummary(
        total=len(audits),
        fact=counts["fact"],
        inference=counts["inference"],
        unknown=counts["unknown"],
    )

"""Tests for the markdown renderer and the pipeline orchestration.

Pipeline tests use mocked Drafter/Auditor instances so we exercise the
wiring (item filtering, error handling) without hitting the network or
the Anthropic API.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ic_memo_copilot.chunking import Chunk
from ic_memo_copilot.edgar import Filing
from ic_memo_copilot.pipeline import DEFAULT_ITEMS_FOR_MEMO, build_memo
from ic_memo_copilot.renderer import render_markdown
from ic_memo_copilot.schema import (
    AuditedMemo,
    AuditSummary,
    Claim,
    ClaimAudit,
    Memo,
    Section,
)


def _sample_audited() -> AuditedMemo:
    memo = Memo(
        ticker="LLY",
        company_name="Eli Lilly and Company",
        filing_form="10-K",
        filing_date="2026-02-12",
        report_period="2025-12-31",
        sections=[
            Section(
                name="Thesis",
                body="LLY's incretin franchise drove a 32% revenue year.",
                claims=[
                    Claim(text="Revenue grew 32%", cite_item="7",
                          cite_excerpt="Revenue for fiscal year 2025 was $52.4 billion"),
                    Claim(text="Patents expire 2028", cite_item="1A",
                          cite_excerpt="Patent expirations beginning in 2028"),
                ],
            ),
        ],
    )
    audits = [
        ClaimAudit(claim_text="Revenue grew 32%", status="fact", reason="matches Item 7"),
        ClaimAudit(claim_text="Patents expire 2028", status="inference",
                   reason="restates Item 1A in stronger terms"),
    ]
    summary = AuditSummary(total=2, fact=1, inference=1, unknown=0)
    return AuditedMemo(memo=memo, audits=audits, summary=summary)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


def test_renderer_produces_header_and_summary_banner():
    md = render_markdown(_sample_audited())
    assert "# Eli Lilly and Company (LLY)" in md
    assert "10-K filed 2026-02-12" in md
    assert "2 claims" in md
    assert "✓ 1 fact" in md and "~ 1 inference" in md and "✗ 0 unknown" in md


def test_renderer_tags_claims_with_glyphs():
    md = render_markdown(_sample_audited())
    # fact glyph for the verified claim, inference glyph for the second
    assert "✓ Revenue grew 32%" in md
    assert "~ Patents expire 2028" in md


def test_renderer_includes_audit_detail_table():
    md = render_markdown(_sample_audited())
    assert "## Audit detail" in md
    assert "| # | Status | Claim | Reason |" in md
    assert "matches Item 7" in md


def test_renderer_escapes_pipe_in_claim_text():
    """Markdown tables break on bare pipes — sanitization is mandatory."""
    a = AuditedMemo(
        memo=Memo(
            ticker="T", company_name="T", filing_form="10-K",
            filing_date="2026-01-01", report_period="2025-12-31",
            sections=[],
        ),
        audits=[ClaimAudit(claim_text="A | B in the title", status="unknown", reason="why")],
        summary=AuditSummary(total=1, fact=0, inference=0, unknown=1),
    )
    md = render_markdown(a)
    # The literal pipe must be escaped, and there are no broken table rows
    assert r"A \| B in the title" in md


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------


def _filing() -> Filing:
    return Filing(
        cik="0000059478", accession="0000059478-26-000013", form="10-K",
        filing_date="2026-02-12", report_date="2025-12-31",
        primary_document="lly-20251231.htm",
    )


def _three_chunks() -> list[Chunk]:
    return [
        Chunk(item="1", title="Business", body="biz", span_start=0, span_end=10),
        Chunk(item="7", title="MD&A", body="mdna", span_start=10, span_end=20),
        Chunk(item="8", title="Financials", body="big financial body", span_start=20, span_end=40),
    ]


def test_build_memo_filters_chunks_to_items_for_memo():
    """The drafter must see exactly the items the caller specified."""
    captured_chunks: list = []

    drafter = MagicMock()
    drafter.draft.side_effect = lambda **kw: (
        captured_chunks.extend(kw["chunks"]) or _sample_audited().memo
    )
    auditor = MagicMock()
    auditor.audit.return_value = _sample_audited().audits

    build_memo(
        ticker="LLY",
        company_name="Eli Lilly and Company",
        filing=_filing(),
        chunks=_three_chunks(),
        drafter=drafter,
        auditor=auditor,
        items_for_memo=["1", "7"],  # explicitly exclude Item 8
    )
    seen_items = sorted({c.item for c in captured_chunks})
    assert seen_items == ["1", "7"]


def test_build_memo_raises_when_no_chunks_match():
    drafter = MagicMock()
    auditor = MagicMock()
    with pytest.raises(ValueError, match="No chunks matched"):
        build_memo(
            ticker="LLY", company_name="LLY", filing=_filing(),
            chunks=_three_chunks(), drafter=drafter, auditor=auditor,
            items_for_memo=["99X"],  # doesn't exist
        )


def test_default_items_for_memo_includes_risks_and_mdna():
    # Sanity: the default selection covers the sections an IC reader cares about
    assert "1A" in DEFAULT_ITEMS_FOR_MEMO  # risks
    assert "7" in DEFAULT_ITEMS_FOR_MEMO   # MD&A
    assert "1" in DEFAULT_ITEMS_FOR_MEMO   # business

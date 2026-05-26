"""Tests for the memo schema + prompt builders.

These tests don't hit the API — they pin the data shapes and the prompt
contents so that later changes to the drafter/auditor can't silently drift
the interfaces.
"""

from __future__ import annotations

import json

from ic_memo_copilot.chunking import Chunk
from ic_memo_copilot.prompts import (
    AUDITOR_SYSTEM_INSTRUCTIONS,
    DEFAULT_MEMO_SECTIONS,
    DRAFTER_SYSTEM_INSTRUCTIONS,
    build_auditor_user_prompt,
    build_drafter_user_prompt,
    format_chunks_for_prompt,
)
from ic_memo_copilot.schema import (
    AuditedMemo,
    AuditSummary,
    Claim,
    ClaimAudit,
    Memo,
    Section,
)


# ---------------------------------------------------------------------------
# Schema round-trip
# ---------------------------------------------------------------------------


def _sample_audited_memo() -> AuditedMemo:
    claim = Claim(text="Revenue was $52.4B in 2025", cite_item="7", cite_excerpt="Revenue ... was $52.4 billion")
    section = Section(name="Financial Highlights", body="Strong year.", claims=[claim])
    memo = Memo(
        ticker="LLY",
        company_name="Eli Lilly and Company",
        filing_form="10-K",
        filing_date="2026-02-12",
        report_period="2025-12-31",
        sections=[section],
    )
    audit = ClaimAudit(claim_text=claim.text, status="fact", reason="Number matches Item 7")
    summary = AuditSummary(total=1, fact=1, inference=0, unknown=0)
    return AuditedMemo(memo=memo, audits=[audit], summary=summary)


def test_audited_memo_round_trips_through_json():
    obj = _sample_audited_memo()
    restored = AuditedMemo.model_validate_json(obj.model_dump_json())
    assert restored == obj


def test_audit_summary_unknown_rate():
    s = AuditSummary(total=10, fact=6, inference=3, unknown=1)
    assert s.unknown_rate == 0.1
    empty = AuditSummary(total=0, fact=0, inference=0, unknown=0)
    assert empty.unknown_rate == 0.0


def test_claim_excerpt_length_capped():
    """LLMs sometimes quote an entire paragraph; we cap so the drafter
    doesn't accidentally cite half a section."""
    import pydantic
    too_long = "x" * 2001
    try:
        Claim(text="t", cite_item="7", cite_excerpt=too_long)
    except pydantic.ValidationError:
        return
    raise AssertionError("Claim should reject cite_excerpt longer than 2000 chars")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def test_default_memo_sections_include_thesis_and_risks():
    assert "Thesis" in DEFAULT_MEMO_SECTIONS
    assert "Key Risks" in DEFAULT_MEMO_SECTIONS


def test_format_chunks_skips_preamble_and_tags_items():
    chunks = [
        Chunk(item="", title="", body="preamble text", span_start=0, span_end=10),
        Chunk(item="1A", title="Risk Factors", body="risky stuff", span_start=10, span_end=20),
        Chunk(item="7", title="MD&A", body="financial discussion", span_start=20, span_end=40),
    ]
    out = format_chunks_for_prompt(chunks)
    assert "preamble text" not in out
    assert "=== Item 1A: Risk Factors ===" in out
    assert "=== Item 7: MD&A ===" in out
    assert "risky stuff" in out


def test_format_chunks_truncates_long_bodies():
    big = "X" * 50_000
    chunks = [Chunk(item="8", title="Financials", body=big, span_start=0, span_end=50_000)]
    out = format_chunks_for_prompt(chunks, max_chars_per_chunk=1000)
    assert len(out) < 5_000  # cap held
    assert "truncated" in out


def test_drafter_user_prompt_includes_ticker_and_sections():
    p = build_drafter_user_prompt(
        ticker="LLY",
        company_name="Eli Lilly and Company",
        filing_form="10-K",
        filing_date="2026-02-12",
        report_period="2025-12-31",
    )
    assert "Eli Lilly and Company" in p and "(LLY)" in p
    assert "10-K" in p and "2026-02-12" in p
    # All default sections appear in the bulleted list
    for s in DEFAULT_MEMO_SECTIONS:
        assert f"- {s}" in p
    # JSON schema is embedded so the drafter knows what to emit
    assert '"cite_item"' in p
    assert '"cite_excerpt"' in p


def test_drafter_system_instructions_forbid_fabrication():
    assert "Faithfulness" in DRAFTER_SYSTEM_INSTRUCTIONS
    assert "verbatim" in DRAFTER_SYSTEM_INSTRUCTIONS.lower()


def test_drafter_system_instructions_address_table_quoting():
    """The v1->v2 demo runs revealed the drafter synthesizing prose-quotes
    of financial tables. The prompt must explicitly forbid that pattern
    with WRONG/RIGHT examples — regress-guard so a future edit doesn't
    silently drop the discipline section."""
    assert "QUOTING DISCIPLINE" in DRAFTER_SYSTEM_INSTRUCTIONS
    assert "WRONG cite_excerpt" in DRAFTER_SYSTEM_INSTRUCTIONS
    assert "RIGHT cite_excerpt" in DRAFTER_SYSTEM_INSTRUCTIONS
    # The specific pattern that broke v2 must be called out
    assert "(2025)" in DRAFTER_SYSTEM_INSTRUCTIONS  # the bad pattern
    assert "20,640 10,590 95" in DRAFTER_SYSTEM_INSTRUCTIONS  # the good pattern
    # v3 demo revealed the drafter dropped "$" symbols from currency rows
    # mimicking the unitless Net income example; reinforce with a $-bearing example
    assert "Revenue $ 65,179" in DRAFTER_SYSTEM_INSTRUCTIONS


def test_auditor_prompt_round_trips_claim_payload():
    claims = [
        {"text": "Revenue was $52.4B", "cite_item": "7", "cite_excerpt": "Revenue ... $52.4 billion"},
        {"text": "Patents expire 2028", "cite_item": "1A", "cite_excerpt": "patent expirations beginning in 2028"},
    ]
    prompt = build_auditor_user_prompt(claims)
    # The payload survives intact so the auditor sees exactly what the drafter wrote
    for c in claims:
        assert c["text"] in prompt
        assert c["cite_excerpt"] in prompt
    # The status taxonomy is named
    assert '"fact"' in prompt and '"inference"' in prompt and '"unknown"' in prompt


def test_auditor_system_instructions_define_status_taxonomy():
    for status in ["fact", "inference", "unknown"]:
        assert f'"{status}"' in AUDITOR_SYSTEM_INSTRUCTIONS

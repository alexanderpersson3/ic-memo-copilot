"""Tests for the drafter and auditor — hermetic, no API calls.

Strategy: build a Mock that mimics ``anthropic.Anthropic().messages.create``,
return a canned response, and assert the drafter/auditor parse it correctly
and pass the right shape into the API call.

For live API tests, see ``test_live_pipeline.py`` (marked live_llm).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ic_memo_copilot.auditor import (
    Auditor,
    AuditorError,
    excerpt_appears_in,
    mechanical_check,
    summarize,
)
from ic_memo_copilot.chunking import Chunk
from ic_memo_copilot.drafter import Drafter, DrafterError, _parse_memo_json
from ic_memo_copilot.edgar import Filing
from ic_memo_copilot.schema import Claim, ClaimAudit, Memo, Section


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _filing() -> Filing:
    return Filing(
        cik="0000059478",
        accession="0000059478-26-000013",
        form="10-K",
        filing_date="2026-02-12",
        report_date="2025-12-31",
        primary_document="lly-20251231.htm",
    )


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            item="1A",
            title="Risk Factors",
            body="Our business faces substantial competition and regulatory scrutiny "
            "from the FDA. Patent expirations beginning in 2028 could materially "
            "affect revenue. Manufacturing scale-up has been a bottleneck.",
            span_start=0,
            span_end=200,
        ),
        Chunk(
            item="7",
            title="MD&A",
            body="Revenue for fiscal year 2025 was $52.4 billion, an increase of 32% "
            "driven primarily by Mounjaro and Zepbound. Operating margin expanded "
            "to 33%.",
            span_start=200,
            span_end=400,
        ),
    ]


def _mock_response_with_text(text: str, usage: dict | None = None) -> SimpleNamespace:
    """Build a SimpleNamespace that quacks like an Anthropic message response."""
    text_block = SimpleNamespace(type="text", text=text)
    usage_obj = SimpleNamespace(**(usage or {"input_tokens": 100, "output_tokens": 200}))
    return SimpleNamespace(
        content=[text_block], usage=usage_obj, stop_reason="end_turn"
    )


# ---------------------------------------------------------------------------
# Drafter
# ---------------------------------------------------------------------------


_VALID_MEMO_JSON = {
    "ticker": "LLY",
    "company_name": "Eli Lilly and Company",
    "filing_form": "10-K",
    "filing_date": "2026-02-12",
    "report_period": "2025-12-31",
    "sections": [
        {
            "name": "Thesis",
            "body": "LLY's incretin franchise drove a 32% revenue year, but patent "
            "cliffs from 2028 cap the runway.",
            "claims": [
                {
                    "text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
                    "cite_item": "7",
                    "cite_excerpt": "Revenue for fiscal year 2025 was $52.4 billion, an increase of 32% driven primarily by Mounjaro and Zepbound.",
                },
                {
                    "text": "Patent expirations starting in 2028 are a material risk.",
                    "cite_item": "1A",
                    "cite_excerpt": "Patent expirations beginning in 2028 could materially affect revenue.",
                },
            ],
        }
    ],
}


def test_drafter_parses_valid_response_into_memo():
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(
        json.dumps(_VALID_MEMO_JSON)
    )

    drafter = Drafter(client=client, model="claude-test")
    memo = drafter.draft(
        filing=_filing(),
        company_name="Eli Lilly and Company",
        ticker="LLY",
        chunks=_chunks(),
    )

    assert memo.ticker == "LLY"
    assert len(memo.sections) == 1
    assert len(memo.sections[0].claims) == 2
    assert memo.sections[0].claims[0].cite_item == "7"


def test_drafter_strips_codefences():
    fenced = "```json\n" + json.dumps(_VALID_MEMO_JSON) + "\n```"
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(fenced)
    drafter = Drafter(client=client)
    memo = drafter.draft(
        filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
    )
    assert memo.ticker == "LLY"


def test_drafter_raises_on_non_json():
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(
        "Sorry, I can't help with that."
    )
    drafter = Drafter(client=client)
    with pytest.raises(DrafterError, match="non-JSON"):
        drafter.draft(
            filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
        )


def test_drafter_raises_on_invalid_schema():
    invalid = json.dumps({"ticker": "LLY"})  # missing required fields
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(invalid)
    drafter = Drafter(client=client)
    with pytest.raises(DrafterError, match="schema"):
        drafter.draft(
            filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
        )


def test_drafter_sends_cached_system_block():
    """Verify the chunks block has cache_control set — caching is what makes
    the auditor call cheap, so if this regresses the bill triples."""
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(
        json.dumps(_VALID_MEMO_JSON)
    )
    drafter = Drafter(client=client)
    drafter.draft(
        filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
    )
    call_kwargs = client.messages.create.call_args.kwargs
    system = call_kwargs["system"]
    # First block is instructions (not cached); second block is chunks (cached)
    assert len(system) == 2
    assert "cache_control" in system[1]
    assert system[1]["cache_control"] == {"type": "ephemeral"}
    # And the chunk body actually made it in
    assert "Item 7" in system[1]["text"]
    assert "Mounjaro" in system[1]["text"]


# ---------------------------------------------------------------------------
# Auditor mechanical check
# ---------------------------------------------------------------------------


def test_excerpt_appears_handles_whitespace_normalization():
    source = "Revenue for fiscal year 2025  was   $52.4 billion."
    excerpt = "Revenue for fiscal year 2025 was $52.4 billion."
    assert excerpt_appears_in(excerpt, source)


def test_excerpt_appears_rejects_fabricated_quote():
    source = "Revenue grew 32% driven by Mounjaro and Zepbound."
    excerpt = "Revenue declined 12% due to FDA actions."
    assert not excerpt_appears_in(excerpt, source)


def test_excerpt_appears_fuzzy_partial_match():
    """When the LLM slightly paraphrases, a long verbatim run should still match."""
    source = "Patent expirations beginning in 2028 could materially affect revenue."
    excerpt = "Patent expirations beginning in 2028"  # 36 chars verbatim
    assert excerpt_appears_in(excerpt, source)


def test_mechanical_check_flags_missing_item():
    memo = Memo(
        ticker="LLY", company_name="LLY", filing_form="10-K",
        filing_date="2026-02-12", report_period="2025-12-31",
        sections=[Section(name="X", body="", claims=[
            Claim(text="Some claim", cite_item="99", cite_excerpt="anything")
        ])],
    )
    results = mechanical_check(memo, _chunks())
    assert results[0] is not None
    assert results[0].status == "unknown"
    assert "not in retrieved context" in results[0].reason


def test_mechanical_check_flags_fabricated_excerpt():
    memo = Memo(
        ticker="LLY", company_name="LLY", filing_form="10-K",
        filing_date="2026-02-12", report_period="2025-12-31",
        sections=[Section(name="X", body="", claims=[
            Claim(text="Bad claim", cite_item="7", cite_excerpt="Revenue declined 50% in 2025")
        ])],
    )
    results = mechanical_check(memo, _chunks())
    assert results[0] is not None
    assert results[0].status == "unknown"
    assert "cite_excerpt not found" in results[0].reason


def test_mechanical_check_passes_real_excerpt():
    memo = Memo(
        ticker="LLY", company_name="LLY", filing_form="10-K",
        filing_date="2026-02-12", report_period="2025-12-31",
        sections=[Section(name="X", body="", claims=[
            Claim(text="Good", cite_item="7",
                  cite_excerpt="Revenue for fiscal year 2025 was $52.4 billion")
        ])],
    )
    results = mechanical_check(memo, _chunks())
    assert results[0] is None  # passes mechanical, awaits LLM


# ---------------------------------------------------------------------------
# Auditor (full path, mocked LLM)
# ---------------------------------------------------------------------------


def _good_memo() -> Memo:
    return Memo.model_validate(_VALID_MEMO_JSON)


def test_auditor_short_circuits_on_fabricated_excerpts():
    """If both claims fabricate excerpts, the LLM is never called."""
    bad_memo = Memo(
        ticker="LLY", company_name="LLY", filing_form="10-K",
        filing_date="2026-02-12", report_period="2025-12-31",
        sections=[Section(name="X", body="", claims=[
            Claim(text="A", cite_item="7", cite_excerpt="Made up quote one"),
            Claim(text="B", cite_item="1A", cite_excerpt="Made up quote two"),
        ])],
    )
    client = MagicMock()
    auditor = Auditor(client=client)
    audits = auditor.audit(bad_memo, _chunks())
    assert all(a.status == "unknown" for a in audits)
    assert not client.messages.create.called


def test_auditor_calls_llm_only_for_claims_that_pass_mechanical_check():
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "fact", "reason": "matches Item 7 verbatim"},
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "inference", "reason": "Item 1A says 'could materially affect'; claim asserts material risk"},
    ]}
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(json.dumps(llm_response))
    auditor = Auditor(client=client)

    audits = auditor.audit(_good_memo(), _chunks())
    assert len(audits) == 2
    statuses = [a.status for a in audits]
    assert "fact" in statuses
    assert "inference" in statuses
    assert client.messages.create.call_count == 1


def test_auditor_uses_cached_system_block():
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "fact", "reason": ""},
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "fact", "reason": ""},
    ]}
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(json.dumps(llm_response))
    auditor = Auditor(client=client)
    auditor.audit(_good_memo(), _chunks())

    system = client.messages.create.call_args.kwargs["system"]
    assert system[1]["cache_control"] == {"type": "ephemeral"}


def test_auditor_raises_when_llm_returns_wrong_count():
    llm_response = {"audits": [
        {"claim_text": "Only one verdict.", "status": "fact", "reason": ""},
    ]}
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text(json.dumps(llm_response))
    auditor = Auditor(client=client)
    with pytest.raises(AuditorError, match="returned 1 audits for 2"):
        auditor.audit(_good_memo(), _chunks())


def test_auditor_raises_on_non_json_response():
    client = MagicMock()
    client.messages.create.return_value = _mock_response_with_text("not json")
    auditor = Auditor(client=client)
    with pytest.raises(AuditorError, match="non-JSON"):
        auditor.audit(_good_memo(), _chunks())


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def test_summarize_counts_by_status():
    audits = [
        ClaimAudit(claim_text="a", status="fact"),
        ClaimAudit(claim_text="b", status="fact"),
        ClaimAudit(claim_text="c", status="inference"),
        ClaimAudit(claim_text="d", status="unknown"),
    ]
    s = summarize(audits)
    assert s.total == 4 and s.fact == 2 and s.inference == 1 and s.unknown == 1
    assert s.unknown_rate == 0.25

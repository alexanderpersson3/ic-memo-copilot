"""Tests for the drafter and auditor — hermetic, no API calls.

Both classes now take a ``ChatClient`` (the provider abstraction). Tests
inject a MagicMock whose ``.complete(...)`` returns a canned ChatResponse,
so the same tests cover both providers without doubling test surface.
"""

from __future__ import annotations

import json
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
from ic_memo_copilot.llm import ChatResponse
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


def _chat_client_returning(text: str) -> MagicMock:
    """Build a MagicMock that quacks like a ChatClient and returns ``text``."""
    cc = MagicMock()
    cc.model = "test-model"
    cc.complete.return_value = ChatResponse(
        text=text,
        model="test-model",
        input_tokens=100,
        output_tokens=200,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    return cc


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
    cc = _chat_client_returning(json.dumps(_VALID_MEMO_JSON))
    drafter = Drafter(chat_client=cc)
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
    drafter = Drafter(chat_client=_chat_client_returning(fenced))
    memo = drafter.draft(
        filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
    )
    assert memo.ticker == "LLY"


def test_drafter_raises_on_non_json():
    drafter = Drafter(chat_client=_chat_client_returning("Sorry, can't help."))
    with pytest.raises(DrafterError, match="non-JSON"):
        drafter.draft(
            filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
        )


def test_drafter_raises_on_invalid_schema():
    cc = _chat_client_returning(json.dumps({"ticker": "LLY"}))  # missing required fields
    drafter = Drafter(chat_client=cc)
    with pytest.raises(DrafterError, match="schema"):
        drafter.draft(
            filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
        )


def test_drafter_passes_cached_context_to_chat_client():
    """The chunks must arrive as cached_context — caching is what makes the
    auditor call cheap. If this regresses, the bill triples."""
    cc = _chat_client_returning(json.dumps(_VALID_MEMO_JSON))
    drafter = Drafter(chat_client=cc)
    drafter.draft(
        filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
    )
    call_kwargs = cc.complete.call_args.kwargs
    assert "Item 7" in call_kwargs["cached_context"]
    assert "Mounjaro" in call_kwargs["cached_context"]
    assert call_kwargs["json_mode"] is True


def test_drafter_raises_on_empty_text():
    drafter = Drafter(chat_client=_chat_client_returning(""))
    with pytest.raises(DrafterError, match="empty text"):
        drafter.draft(
            filing=_filing(), company_name="LLY", ticker="LLY", chunks=_chunks()
        )


# ---------------------------------------------------------------------------
# Auditor mechanical check (unchanged — no LLM involved)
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
    source = "Patent expirations beginning in 2028 could materially affect revenue."
    excerpt = "Patent expirations beginning in 2028"
    assert excerpt_appears_in(excerpt, source)


def test_excerpt_appears_handles_table_row_quote_compaction():
    """SEC HTML tables put each cell on its own line. After bs4 .get_text()
    + whitespace normalization, the source reads '... Revenue $ 65,179 $
    45,043 ...' (single space between currency and number). When the
    drafter quotes that table row, it tends to join the dollar sign to its
    number ('$65,179'). The strict space-normalized check misses this; a
    compact-form (no-whitespace) fallback recovers it."""
    source = "Item 7 results: Revenue $ 65,179 $ 45,043 45 Net income 20,640 10,590 95"
    excerpt = "Revenue $65,179 $45,043 45"
    assert excerpt_appears_in(excerpt, source)


def test_excerpt_compact_fallback_still_rejects_fabrications():
    """Compact-form fallback must not over-match: a quote that has no
    overlap with the source still fails, even with spaces stripped."""
    source = "Revenue grew 32% driven by Mounjaro and Zepbound."
    excerpt = "Revenue collapsed by half"  # share NO meaningful run
    assert not excerpt_appears_in(excerpt, source)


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
    assert results[0] is None


# ---------------------------------------------------------------------------
# Auditor (full path, mocked ChatClient)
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
    cc = MagicMock()
    cc.model = "test-model"
    auditor = Auditor(chat_client=cc)
    audits = auditor.audit(bad_memo, _chunks())
    assert all(a.status == "unknown" for a in audits)
    assert not cc.complete.called


def test_auditor_calls_llm_only_for_claims_that_pass_mechanical_check():
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "fact", "reason": "matches Item 7 verbatim"},
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "inference", "reason": "Item 1A says 'could materially affect'"},
    ]}
    cc = _chat_client_returning(json.dumps(llm_response))
    auditor = Auditor(chat_client=cc)
    audits = auditor.audit(_good_memo(), _chunks())
    assert len(audits) == 2
    assert {a.status for a in audits} == {"fact", "inference"}
    assert cc.complete.call_count == 1


def test_auditor_passes_cached_context_to_chat_client():
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "fact", "reason": ""},
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "fact", "reason": ""},
    ]}
    cc = _chat_client_returning(json.dumps(llm_response))
    auditor = Auditor(chat_client=cc)
    auditor.audit(_good_memo(), _chunks())
    call_kwargs = cc.complete.call_args.kwargs
    assert "Item 1A" in call_kwargs["cached_context"]
    assert "Item 7" in call_kwargs["cached_context"]
    assert call_kwargs["json_mode"] is True


def test_auditor_raises_when_llm_returns_wrong_count():
    llm_response = {"audits": [
        {"claim_text": "Only one verdict.", "status": "fact", "reason": ""},
    ]}
    cc = _chat_client_returning(json.dumps(llm_response))
    auditor = Auditor(chat_client=cc)
    with pytest.raises(AuditorError, match="returned 1 audits for 2"):
        auditor.audit(_good_memo(), _chunks())


def test_auditor_raises_on_non_json_response():
    cc = _chat_client_returning("not json")
    auditor = Auditor(chat_client=cc)
    with pytest.raises(AuditorError, match="non-JSON"):
        auditor.audit(_good_memo(), _chunks())


def test_auditor_tolerates_plural_status_from_llm():
    """LLMs drift on enum cosmetics; the audit boundary coerces them.
    'facts' -> 'fact', 'unsupported' -> 'unknown', etc."""
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "facts", "reason": "matches"},   # plural drift
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "UNSUPPORTED", "reason": "weak"},  # synonym + caps
    ]}
    cc = _chat_client_returning(json.dumps(llm_response))
    auditor = Auditor(chat_client=cc)
    audits = auditor.audit(_good_memo(), _chunks())
    assert audits[0].status == "fact"
    assert audits[1].status == "unknown"


def test_auditor_raises_on_unrecognized_status():
    """If the LLM emits something we can't even guess at, fail loudly so
    the human catches it rather than silently dropping the verdict."""
    llm_response = {"audits": [
        {"claim_text": "Revenue grew 32% in 2025, driven by Mounjaro and Zepbound.",
         "status": "totallymadeupstatus", "reason": ""},
        {"claim_text": "Patent expirations starting in 2028 are a material risk.",
         "status": "fact", "reason": ""},
    ]}
    cc = _chat_client_returning(json.dumps(llm_response))
    auditor = Auditor(chat_client=cc)
    with pytest.raises(Exception):  # pydantic ValidationError surfaces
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

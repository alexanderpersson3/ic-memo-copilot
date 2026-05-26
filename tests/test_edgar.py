"""Tests for the SEC EDGAR fetcher.

Fast tests (default) use bundled JSON fixtures and a stubbed HTTP session, so
they run offline in <1s. The `slow` marker is for one end-to-end test that
hits live data.sec.gov — useful for catching upstream schema drift, run
manually with `pytest -m slow`.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from ic_memo_copilot.edgar import (
    EdgarClient,
    EdgarError,
    Filing,
    cik_from_ticker,
    require_user_agent,
)


FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# user-agent guard — SEC throttles missing UAs, so we fail closed
# ---------------------------------------------------------------------------


def test_require_user_agent_rejects_empty(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(EdgarError, match="SEC_EDGAR_USER_AGENT"):
        require_user_agent()


def test_require_user_agent_rejects_blank(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "   ")
    with pytest.raises(EdgarError, match="SEC_EDGAR_USER_AGENT"):
        require_user_agent()


def test_require_user_agent_accepts_well_formed(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    assert require_user_agent() == "Test User test@example.com"


# ---------------------------------------------------------------------------
# ticker -> CIK resolution
# ---------------------------------------------------------------------------


def test_cik_from_ticker_maps_lly_to_padded_cik(monkeypatch):
    fake_session = Mock()
    fake_session.get.return_value = Mock(
        status_code=200,
        json=lambda: {
            "0": {"cik_str": 59478, "ticker": "LLY", "title": "ELI LILLY & Co"},
            "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        },
    )
    cik = cik_from_ticker("LLY", session=fake_session)
    # EDGAR canonical form is the 10-digit zero-padded CIK
    assert cik == "0000059478"


def test_cik_from_ticker_is_case_insensitive(monkeypatch):
    fake_session = Mock()
    fake_session.get.return_value = Mock(
        status_code=200,
        json=lambda: {"0": {"cik_str": 59478, "ticker": "LLY", "title": "ELI LILLY & Co"}},
    )
    assert cik_from_ticker("lly", session=fake_session) == "0000059478"


def test_cik_from_ticker_raises_on_unknown(monkeypatch):
    fake_session = Mock()
    fake_session.get.return_value = Mock(
        status_code=200,
        json=lambda: {"0": {"cik_str": 1, "ticker": "ZZZ", "title": "Nope"}},
    )
    with pytest.raises(EdgarError, match="UNKNOWN"):
        cik_from_ticker("UNKNOWN", session=fake_session)


# ---------------------------------------------------------------------------
# fetch_filings: query submissions JSON, filter by form
# ---------------------------------------------------------------------------


def _stub_session_with_fixture(path: Path) -> Mock:
    """Return a Mock requests.Session whose .get(...).json() yields fixture."""
    data = json.loads(path.read_text())
    session = Mock()
    session.get.return_value = Mock(status_code=200, json=lambda: data)
    return session


def test_fetch_filings_filters_by_form(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = _stub_session_with_fixture(FIXTURES / "lly_submissions_subset.json")
    client = EdgarClient(session=session)
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    # The fixture has 3 10-Ks and one 8-K; only 10-Ks survive the filter.
    assert len(filings) == 3
    assert all(f.form == "10-K" for f in filings)


def test_fetch_filings_sorts_newest_first(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = _stub_session_with_fixture(FIXTURES / "lly_submissions_subset.json")
    client = EdgarClient(session=session)
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    # The fixture intentionally lists 10-Ks out of order; the client sorts.
    dates = [f.filing_date for f in filings]
    assert dates == sorted(dates, reverse=True)
    assert filings[0].accession == "0000059478-26-000013"  # 2026-02-12, newest


def test_filing_primary_document_url_is_correct(monkeypatch):
    """The Archives URL has a precise shape; off-by-one in CIK padding or
    accession-no-dashes is the most common bug, so pin it down."""
    f = Filing(
        cik="0000059478",
        accession="0000059478-26-000013",
        form="10-K",
        filing_date="2026-02-12",
        report_date="2025-12-31",
        primary_document="lly-20251231.htm",
    )
    # Archives uses unpadded CIK (int) and accession with dashes stripped.
    assert f.primary_document_url == (
        "https://www.sec.gov/Archives/edgar/data/59478/"
        "000005947826000013/lly-20251231.htm"
    )


def test_fetch_filings_propagates_http_error(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = Mock()
    session.get.return_value = Mock(status_code=429, text="rate-limited")
    client = EdgarClient(session=session)
    with pytest.raises(EdgarError, match="429"):
        client.fetch_filings(cik="0000059478", form="10-K")


def test_fetch_latest_returns_first(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = _stub_session_with_fixture(FIXTURES / "lly_submissions_subset.json")
    client = EdgarClient(session=session)
    latest = client.fetch_latest(cik="0000059478", form="10-K")
    assert latest.accession == "0000059478-26-000013"
    assert latest.report_date == "2025-12-31"


# ---------------------------------------------------------------------------
# offline mode: read submissions JSON from data/sample/, do not hit network
# ---------------------------------------------------------------------------


def test_offline_mode_loads_from_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    cache_dir = tmp_path / "sample"
    cache_dir.mkdir()
    # Mirror the layout the production EdgarClient.cache(...) writes.
    fixture = json.loads((FIXTURES / "lly_submissions_subset.json").read_text())
    (cache_dir / "CIK0000059478_submissions.json").write_text(json.dumps(fixture))

    # offline=True means: never construct a network session
    client = EdgarClient(offline=True, cache_dir=cache_dir)
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    assert len(filings) == 3


# ---------------------------------------------------------------------------
# Live integration: run with `pytest -m slow` to validate against real EDGAR.
# Skipped by default so CI stays hermetic.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_live_lly_10k_resolves(monkeypatch):
    # Smoke test: hit the real endpoint and confirm we can find LLY's 10-Ks.
    # If this breaks, EDGAR changed their schema — investigate before
    # silently catching the exception.
    import os
    if not os.environ.get("SEC_EDGAR_USER_AGENT"):
        pytest.skip("SEC_EDGAR_USER_AGENT not set; cannot hit live EDGAR")
    client = EdgarClient()
    latest = client.fetch_latest(cik="0000059478", form="10-K")
    assert latest.form == "10-K"
    assert latest.primary_document.startswith("lly-")

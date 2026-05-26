"""Tests for EdgarClient.fetch_document — pulls the primary document bytes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from ic_memo_copilot.edgar import EdgarClient, EdgarError, Filing

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_FILING = Filing(
    cik="0000059478",
    accession="0000059478-26-000013",
    form="10-K",
    filing_date="2026-02-12",
    report_date="2025-12-31",
    primary_document="lly-20251231.htm",
)


def test_fetch_document_online_returns_body_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = Mock()
    session.get.return_value = Mock(status_code=200, text="<html>10-K body</html>")
    client = EdgarClient(session=session, cache_dir=tmp_path)

    body = client.fetch_document(SAMPLE_FILING)
    assert body == "<html>10-K body</html>"

    # Cache layout: {accession_nodash}_{primaryDocument}
    cached = tmp_path / "000005947826000013_lly-20251231.htm"
    assert cached.exists()
    assert cached.read_text() == "<html>10-K body</html>"


def test_fetch_document_offline_reads_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    # Pre-seed cache
    cached = tmp_path / "000005947826000013_lly-20251231.htm"
    cached.write_text("<html>cached body</html>")

    client = EdgarClient(offline=True, cache_dir=tmp_path)
    body = client.fetch_document(SAMPLE_FILING)
    assert body == "<html>cached body</html>"


def test_fetch_document_offline_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    client = EdgarClient(offline=True, cache_dir=tmp_path)
    with pytest.raises(EdgarError, match="cached document"):
        client.fetch_document(SAMPLE_FILING)


def test_fetch_document_propagates_http_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Test User test@example.com")
    session = Mock()
    session.get.return_value = Mock(status_code=403, text="forbidden")
    client = EdgarClient(session=session, cache_dir=tmp_path)
    with pytest.raises(EdgarError, match="403"):
        client.fetch_document(SAMPLE_FILING)

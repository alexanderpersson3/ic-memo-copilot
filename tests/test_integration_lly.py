"""End-to-end integration tests against the cached real Eli Lilly 10-K.

Marked ``slow`` so they don't run on every save. They use the *cached* HTML
shipped in ``data/sample/``, so they don't need network — but they exercise
the full fetch_filings -> fetch_document -> chunk -> retrieve pipeline on a
real, 2.4 MB SEC filing instead of a synthetic fixture.

These catch the class of bug the synthetic fixture cannot: TOC duplication,
inline-XBRL quirks, modern Items (1C cybersecurity, 9C HKE disclosure), and
real prose density that distorts BM25 ranking.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ic_memo_copilot.chunking import chunk_10k
from ic_memo_copilot.edgar import EdgarClient
from ic_memo_copilot.retrieval import get_chunks_by_item, retrieve_top_k

REPO_ROOT = Path(__file__).parent.parent
CACHE = REPO_ROOT / "data" / "sample"


pytestmark = pytest.mark.slow


def _client() -> EdgarClient:
    return EdgarClient(offline=True, cache_dir=CACHE)


def test_real_lly_10k_is_cached():
    """Bundled offline demo precondition: both submissions + 10-K HTML must
    be in data/sample/. If this test fails the repo is broken for end users."""
    assert (CACHE / "CIK0000059478_submissions.json").exists(), (
        "Missing LLY submissions cache — run the live fetcher to seed it"
    )
    cached_doc = CACHE / "000005947826000013_lly-20251231.htm"
    assert cached_doc.exists(), f"Missing LLY 10-K cache at {cached_doc}"
    # Should be >1MB; less than that and the cache is corrupt/truncated
    assert cached_doc.stat().st_size > 1_000_000


def test_real_lly_chunks_into_expected_items():
    client = _client()
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    html = client.fetch_document(filings[0])
    chunks = chunk_10k(html)
    item_ids = sorted({c.item for c in chunks if c.item})
    # Real SEC 10-K structure: Items 1, 1A, 1B, 1C (cyber, 2023+), 2-9,
    # 9A, 9B, 9C (HKE, 2024+), 10-16. Allow some flexibility for filer choices.
    must_have = {"1", "1A", "7", "7A", "8"}
    assert must_have.issubset(set(item_ids)), (
        f"Missing core Items: {must_have - set(item_ids)} (got {item_ids})"
    )
    # Total distinct items should be in [15, 25] — sanity bounds
    assert 15 <= len(item_ids) <= 25, f"Suspicious Item count: {len(item_ids)}"


def test_real_lly_item_1a_mentions_actual_risk_language():
    client = _client()
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    html = client.fetch_document(filings[0])
    chunks = chunk_10k(html)
    item_1a = get_chunks_by_item(chunks, "1A")
    assert len(item_1a) == 1
    body = item_1a[0].body.lower()
    # Pharma 10-K Item 1A should mention regulators, IP, and pricing
    for token in ["fda", "patent", "competition"]:
        assert token in body, f"Item 1A missing expected term {token!r}"


def test_real_lly_mdna_retrieves_for_product_queries():
    """Scoped retrieval pattern: ask Item 7 about specific products."""
    client = _client()
    filings = client.fetch_filings(cik="0000059478", form="10-K")
    html = client.fetch_document(filings[0])
    chunks = chunk_10k(html)
    mdna = get_chunks_by_item(chunks, "7")
    assert len(mdna) == 1
    body = mdna[0].body.lower()
    # LLY's MD&A in FY2025 should reference at least one of these flagships
    flagships = ["mounjaro", "zepbound", "verzenio", "trulicity", "taltz"]
    assert any(p in body for p in flagships), (
        f"MD&A missing all LLY flagships ({flagships}) — re-check filing"
    )

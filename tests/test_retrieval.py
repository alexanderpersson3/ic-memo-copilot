"""Tests for the BM25 retriever.

The retriever ranks Chunks by lexical relevance to a query. It's deliberately
deterministic — no embedding model, no API call. For a structured document
with proper-noun queries (drug names, regulatory bodies, product lines), BM25
is a strong baseline; embeddings come later if the benchmark says they should.
"""

from __future__ import annotations

from pathlib import Path

from ic_memo_copilot.chunking import chunk_10k
from ic_memo_copilot.retrieval import get_chunks_by_item, retrieve_top_k

FIXTURES = Path(__file__).parent / "fixtures"


def _synthetic_chunks():
    return chunk_10k((FIXTURES / "synthetic_10k.html").read_text())


def test_retrieves_risk_factors_for_risk_query():
    chunks = _synthetic_chunks()
    top = retrieve_top_k(chunks, query="risk factors FDA patent", k=1)
    assert top[0].item == "1A"


def test_retrieves_mdna_for_revenue_query():
    chunks = _synthetic_chunks()
    top = retrieve_top_k(chunks, query="revenue growth operating margin Mounjaro", k=1)
    assert top[0].item == "7"


def test_top_k_returns_exactly_k_when_k_smaller_than_corpus():
    chunks = _synthetic_chunks()
    out = retrieve_top_k(chunks, query="revenue", k=2)
    assert len(out) == 2


def test_top_k_caps_at_corpus_size():
    """If k > number of chunks, return all of them, not raise."""
    chunks = _synthetic_chunks()
    out = retrieve_top_k(chunks, query="anything", k=999)
    assert len(out) == len(chunks)


def test_empty_query_returns_no_results():
    chunks = _synthetic_chunks()
    out = retrieve_top_k(chunks, query="", k=5)
    assert out == []


def test_get_chunks_by_item_filters_correctly():
    chunks = _synthetic_chunks()
    only_1a = get_chunks_by_item(chunks, "1A")
    assert len(only_1a) == 1
    assert only_1a[0].item == "1A"
    assert "FDA" in only_1a[0].body


def test_get_chunks_by_item_supports_multiple_ids():
    chunks = _synthetic_chunks()
    risk_and_mdna = get_chunks_by_item(chunks, "1A", "7")
    items = sorted(c.item for c in risk_and_mdna)
    assert items == ["1A", "7"]


def test_section_scoped_retrieval_returns_only_that_section():
    """The drafter's real pattern: scope to Item 1A, then BM25-rank within."""
    chunks = _synthetic_chunks()
    risk_chunks = get_chunks_by_item(chunks, "1A")
    top = retrieve_top_k(risk_chunks, query="patent FDA", k=1)
    assert top[0].item == "1A"

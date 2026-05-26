"""Tests for the 10-K chunker.

10-Ks have an SEC-mandated structure (Items 1, 1A, 1B, 7, 8, ...). The chunker
strips HTML, locates Item boundaries by regex, and emits one Chunk per Item
with its title, body, and source-text offsets. Those offsets are what the
audit gate uses to prove a memo claim came from a specific span.
"""

from __future__ import annotations

from pathlib import Path

from ic_memo_copilot.chunking import Chunk, chunk_10k

FIXTURES = Path(__file__).parent / "fixtures"


def _load_synthetic() -> str:
    return (FIXTURES / "synthetic_10k.html").read_text()


def test_chunker_returns_one_chunk_per_item():
    chunks = chunk_10k(_load_synthetic())
    items = [c.item for c in chunks if c.item]  # ignore preamble chunks
    assert items == ["1", "1A", "1B", "7", "8"]


def test_chunker_extracts_titles():
    chunks = {c.item: c for c in chunk_10k(_load_synthetic()) if c.item}
    assert "BUSINESS" in chunks["1"].title.upper()
    assert "RISK FACTORS" in chunks["1A"].title.upper()
    assert "DISCUSSION AND ANALYSIS" in chunks["7"].title.upper()


def test_chunker_body_contains_section_text_but_not_next_section():
    chunks = {c.item: c for c in chunk_10k(_load_synthetic()) if c.item}
    # Item 1A talks about FDA, EMA, patents
    assert "FDA" in chunks["1A"].body
    assert "patent expirations" in chunks["1A"].body
    # Item 1A must NOT bleed into Item 7's MD&A content
    assert "Mounjaro" not in chunks["1A"].body
    assert "Mounjaro" in chunks["7"].body


def test_chunker_offsets_round_trip():
    """The span_start/span_end offsets must point at the chunk's body in the
    cleaned source text. The auditor relies on this to highlight cited spans.
    """
    text_chunks = chunk_10k(_load_synthetic())
    # Build the same cleaned-text basis the chunker used by re-extracting.
    # We don't import the helper; instead, we verify offsets by checking the
    # source text slice contains the chunk body's first 40 chars.
    from ic_memo_copilot.chunking import html_to_text

    full_text = html_to_text(_load_synthetic())
    for c in text_chunks:
        if not c.item or not c.body:
            continue
        sliced = full_text[c.span_start : c.span_end]
        # Allow generous slack — chunker may include the heading in its slice
        head = c.body[:40]
        assert head in sliced, f"chunk {c.item}: body not within span [{c.span_start},{c.span_end})"


def test_chunker_handles_no_items_gracefully():
    """If the doc has no Item headings (e.g. an 8-K), chunker returns a
    single preamble chunk with item=''."""
    html = "<html><body><p>Just some text. No items at all.</p></body></html>"
    chunks = chunk_10k(html)
    assert len(chunks) == 1
    assert chunks[0].item == ""
    assert "Just some text" in chunks[0].body


def test_chunk_is_pydantic_model():
    """Chunks must round-trip through JSON for caching and audit logs."""
    c = Chunk(item="1A", title="Risk Factors", body="Stuff", span_start=10, span_end=20)
    restored = Chunk.model_validate_json(c.model_dump_json())
    assert restored == c


def test_dedupe_keeps_longest_body_when_item_appears_twice():
    """SEC 10-Ks have a TOC that lists every Item with a page number, then the
    actual section appears later. Chunker must keep the real section."""
    html = """<html><body>
    <p>ITEM 1A. RISK FACTORS</p><p>25</p>
    <p>ITEM 7. MD&amp;A</p><p>43</p>
    <p>ITEM 1A. RISK FACTORS</p><p>Long paragraph about substantial risks
    including FDA, EMA, patent cliffs, and pricing pressure across all
    therapeutic areas. This is the real section body.</p>
    <p>ITEM 7. MD&amp;A</p><p>Long paragraph about revenue, operating margin,
    R&amp;D investment, and segment performance. This is the real MD&amp;A.</p>
    </body></html>"""
    chunks = {c.item: c for c in chunk_10k(html) if c.item}
    # Only 2 distinct items survive — the real ones, not the TOC stubs.
    assert set(chunks.keys()) == {"1A", "7"}
    assert "substantial risks" in chunks["1A"].body
    assert "operating margin" in chunks["7"].body
    # Page-number bodies must have been dropped
    assert chunks["1A"].body != "25"
    assert chunks["7"].body != "43"

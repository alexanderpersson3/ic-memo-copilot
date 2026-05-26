"""10-K HTML -> Item-sectioned chunks.

10-Ks have an SEC-mandated structure (Item 1 Business, 1A Risk Factors,
1B Unresolved Staff Comments, 2 Properties, 3 Legal Proceedings, 4 Mine Safety,
5 Market for Registrant's Common Equity, 6 Reserved, 7 MD&A, 7A Quantitative
& Qualitative Disclosures, 8 Financial Statements, 9 Changes & Disagreements,
9A Controls & Procedures, 9B Other Information, 10–14 Part III, 15 Exhibits).

The chunker:

1. Strips HTML to plain text (preserving whitespace structure).
2. Finds Item N(A?) boundaries by regex.
3. Emits one ``Chunk`` per section with its body, title, and source-text
   offsets. The offsets are what the audit gate uses to highlight cited spans.

Why regex over the cleaned text instead of DOM heading detection: 10-K HTML
varies wildly across filers — Lilly's <b> tags, Microsoft's <span> classes,
Apple's <p> wrappers — but every one of them types "ITEM 1A." somewhere visible
because the SEC requires it. The cleaned-text regex is the lowest-common-
denominator that works across filers.
"""

from __future__ import annotations

import re
import warnings
from typing import List

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Domain model
# ---------------------------------------------------------------------------


class Chunk(BaseModel):
    """One section of a 10-K, with offsets back into the cleaned source text."""

    item: str = Field(..., description="Item id like '1A', '7', or '' for preamble")
    title: str = Field(..., description="Heading after the Item id, uppercase as-is")
    body: str = Field(..., description="Section text content, whitespace-normalized")
    span_start: int = Field(..., ge=0, description="Inclusive offset into cleaned text")
    span_end: int = Field(..., ge=0, description="Exclusive offset into cleaned text")


# ---------------------------------------------------------------------------
# HTML -> text
# ---------------------------------------------------------------------------


def html_to_text(html: str) -> str:
    """Clean HTML into a single text block suitable for regex section splitting.

    Uses lxml under bs4 for speed. Drops script/style/header/footer noise.
    Normalizes runs of whitespace to single spaces *within a paragraph* but
    keeps paragraph breaks as double newlines, so Item-heading detection
    can rely on the headings sitting on their own lines.
    """
    # Modern 10-Ks are inline XBRL (XHTML + <ix:*> tags); bs4 warns these look
    # XML-ish even though lxml's HTML parser handles them fine.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "meta", "link"]):
        tag.decompose()

    # Get text with paragraph breaks preserved.
    raw = soup.get_text(separator="\n", strip=True)

    # Collapse runs of >2 newlines to exactly 2, and runs of spaces/tabs to one.
    out = re.sub(r"[ \t]+", " ", raw)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------

# Matches "ITEM 1." or "ITEM 1A." or "Item 7A" with optional trailing dot.
# Anchored to a line start (after html_to_text) so body text mentioning
# "see Item 1A" doesn't get picked up as a new section.
_ITEM_RE = re.compile(
    r"(?m)^\s*ITEM\s+(?P<num>\d{1,2})(?P<sub>[A-Z]?)\.?\s*[\.\:\-]?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)


def chunk_10k(html: str) -> List[Chunk]:
    """Parse 10-K HTML into one Chunk per Item section.

    Detects every Item heading occurrence (the document's TOC will produce
    duplicates), then dedupes by Item id keeping the longest body — TOC
    entries are always tiny page-number strings; real sections are paragraphs.

    If no Item headings are found (e.g. the document isn't a 10-K), returns
    a single chunk containing the entire cleaned text with item=''. That
    fallback keeps the downstream retriever working on non-standard docs.
    """
    text = html_to_text(html)
    matches = list(_ITEM_RE.finditer(text))

    if not matches:
        # No Items detected — yield the whole document as one preamble chunk.
        return [Chunk(item="", title="", body=text, span_start=0, span_end=len(text))]

    raw_chunks: List[Chunk] = []

    # Optional preamble: anything before the first Item heading.
    first_start = matches[0].start()
    if first_start > 0:
        preamble = text[:first_start].strip()
        if preamble:
            raw_chunks.append(
                Chunk(item="", title="", body=preamble, span_start=0, span_end=first_start)
            )

    # One raw chunk per detected Item match — duplicates resolved below.
    for i, m in enumerate(matches):
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        item_num = m.group("num")
        item_sub = (m.group("sub") or "").upper()
        item_id = f"{item_num}{item_sub}"
        title = (m.group("rest") or "").strip()

        body = text[body_start:body_end].strip()
        raw_chunks.append(
            Chunk(
                item=item_id,
                title=title,
                body=body,
                span_start=body_start,
                span_end=body_end,
            )
        )

    return _dedupe_by_longest_body(raw_chunks)


def _dedupe_by_longest_body(chunks: List[Chunk]) -> List[Chunk]:
    """For each Item id, keep the chunk with the longest body.

    The preamble chunk (item='') is always kept. This is the cheap, robust
    fix for the SEC 10-K Table-of-Contents problem: every Item gets matched
    once in the TOC (body = page number) and once in its real section
    (body = paragraphs). Real sections always have longer bodies.

    Preserves source-text order for the surviving chunks so downstream
    consumers can iterate the document in reading order.
    """
    by_item: dict[str, Chunk] = {}
    for c in chunks:
        if c.item == "":
            # Preserve every preamble chunk (the empty-item key won't dedupe).
            # In practice there's only one, but be defensive.
            existing = by_item.get(f"__preamble_{c.span_start}__")
            if existing is None or len(c.body) > len(existing.body):
                by_item[f"__preamble_{c.span_start}__"] = c
            continue
        existing = by_item.get(c.item)
        if existing is None or len(c.body) > len(existing.body):
            by_item[c.item] = c

    return sorted(by_item.values(), key=lambda c: c.span_start)

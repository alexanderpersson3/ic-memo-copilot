"""High-level pipeline: ticker -> AuditedMemo.

This is the function the CLI calls. It wires the EDGAR fetcher, chunker,
retriever, drafter, and auditor into a single end-to-end run. Keeping it
all in one function (rather than spreading across the CLI) makes it
trivially callable from a notebook or a script.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from .auditor import Auditor, summarize
from .chunking import Chunk, chunk_10k
from .drafter import Drafter
from .edgar import EdgarClient, Filing
from .schema import AuditedMemo

logger = logging.getLogger(__name__)

# Items that always go into the drafter context. Chosen to balance coverage
# (Business, Risks, MD&A) against context-window economy (skip Item 8
# Financial Statements — it's 100K+ chars and the drafter will derive the
# headline numbers from MD&A anyway in v1).
DEFAULT_ITEMS_FOR_MEMO: List[str] = ["1", "1A", "1C", "3", "7", "7A"]


def build_memo(
    *,
    ticker: str,
    company_name: str,
    filing: Filing,
    chunks: List[Chunk],
    drafter: Drafter,
    auditor: Auditor,
    items_for_memo: Optional[List[str]] = None,
) -> AuditedMemo:
    """Run drafter → auditor → summary, given pre-fetched chunks.

    Use :func:`run_pipeline` for the fully wrapped end-to-end. This
    function is exposed for tests that want to supply chunks directly.
    """
    items_for_memo = items_for_memo or DEFAULT_ITEMS_FOR_MEMO
    item_set = {x.upper() for x in items_for_memo}
    context_chunks = [c for c in chunks if c.item.upper() in item_set]

    if not context_chunks:
        raise ValueError(
            f"No chunks matched items_for_memo={items_for_memo}; "
            f"available items: {sorted({c.item for c in chunks if c.item})}"
        )

    logger.info(
        "Drafting memo over %d chunks (items: %s)",
        len(context_chunks),
        sorted(c.item for c in context_chunks),
    )

    memo = drafter.draft(
        filing=filing,
        company_name=company_name,
        ticker=ticker,
        chunks=context_chunks,
    )
    audits = auditor.audit(memo, context_chunks)
    summary = summarize(audits)

    logger.info(
        "Audit summary: total=%d fact=%d inference=%d unknown=%d (unknown_rate=%.1f%%)",
        summary.total, summary.fact, summary.inference, summary.unknown,
        summary.unknown_rate * 100,
    )

    return AuditedMemo(memo=memo, audits=audits, summary=summary)


def run_pipeline(
    *,
    ticker: str,
    form: str = "10-K",
    edgar_client: EdgarClient,
    drafter: Drafter,
    auditor: Auditor,
    items_for_memo: Optional[List[str]] = None,
) -> AuditedMemo:
    """End-to-end: ticker → latest filing → chunks → AuditedMemo.

    ``edgar_client`` may be online or offline; pipeline is agnostic.
    """
    from .edgar import cik_from_ticker

    cik = cik_from_ticker(ticker)
    filing = edgar_client.fetch_latest(cik=cik, form=form)

    # Company name pulled from submissions JSON.
    company_name = _company_name_from_cache(edgar_client, cik)

    html = edgar_client.fetch_document(filing)
    chunks = chunk_10k(html)

    return build_memo(
        ticker=ticker,
        company_name=company_name,
        filing=filing,
        chunks=chunks,
        drafter=drafter,
        auditor=auditor,
        items_for_memo=items_for_memo,
    )


def _company_name_from_cache(client: EdgarClient, cik: str) -> str:
    """Best-effort company name pull. Falls back to the CIK if unavailable."""
    try:
        data = client._load_submissions(cik)  # type: ignore[attr-defined]
        return data.get("name") or f"CIK {cik}"
    except Exception:
        return f"CIK {cik}"

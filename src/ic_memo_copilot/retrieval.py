"""BM25 retrieval over 10-K chunks.

Intentionally deterministic and LLM-free: BM25 is a strong baseline for
structured documents with proper-noun queries (drug names, regulatory
bodies, product lines). Embeddings join the stack later, when a benchmark
suite proves BM25 misses something specific — not before.

The chunker emits one Chunk per Item; we tokenize each Chunk's body once,
rank by BM25 score against the query, and return the top-k.
"""

from __future__ import annotations

import re
from typing import List

from rank_bm25 import BM25Okapi

from .chunking import Chunk


_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]+")


def _tokenize(s: str) -> List[str]:
    """Lowercase word tokenizer. Keeps hyphenated names ('Mounjaro-3') intact
    but drops standalone punctuation."""
    return [t.lower() for t in _TOKEN_RE.findall(s)]


def get_chunks_by_item(chunks: List[Chunk], *item_ids: str) -> List[Chunk]:
    """Filter chunks to one or more Item ids (e.g. '1A', '7').

    The drafter scopes retrieval by Item rather than relying on global BM25
    ranking: for finance prose, the highest-information-density section
    (Item 1 Business) tends to win term-overlap regardless of query intent.
    Asking 'give me Item 1A for risk language' is the right primitive.
    """
    wanted = {x.upper() for x in item_ids}
    return [c for c in chunks if c.item.upper() in wanted]


def retrieve_top_k(chunks: List[Chunk], query: str, k: int = 5) -> List[Chunk]:
    """Return the top-k chunks by BM25 score for ``query``.

    Empty query returns empty list. ``k`` is silently capped at ``len(chunks)``
    so callers don't have to bounds-check.

    Known limitation: BM25 favours information-dense sections (Item 1
    Business) for proper-noun queries because they mention everything once.
    For section-specific retrieval, filter with :func:`get_chunks_by_item`
    first, then BM25-rank within the subset.
    """
    if not query.strip():
        return []
    if not chunks:
        return []

    corpus_tokens = [_tokenize(c.body) for c in chunks]
    # rank_bm25 requires every doc to be non-empty; substitute placeholder
    # for empty bodies so the indexer doesn't crash.
    corpus_tokens = [t or ["__empty__"] for t in corpus_tokens]

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(zip(scores, range(len(chunks))), key=lambda x: x[0], reverse=True)
    k = min(k, len(chunks))
    return [chunks[i] for _, i in ranked[:k]]

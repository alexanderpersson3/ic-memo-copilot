"""Pydantic schemas for the memo pipeline.

Three layers:

* :class:`Claim` — one factual assertion plus its citation. The drafter
  emits these; the auditor labels them.
* :class:`Section` — a logical part of the memo (Thesis, Financials, ...)
  containing prose and a list of claims.
* :class:`Memo` — the whole thing.

The auditor returns :class:`ClaimAudit` records (one per claim), and the
pipeline wraps everything in :class:`AuditedMemo` for rendering / persistence.

All models round-trip through JSON so we can cache and replay them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# Status taxonomy is deliberately tight — fluent middle-ground language
# is the failure mode we're guarding against.
ClaimStatus = Literal["fact", "inference", "unknown"]


class Claim(BaseModel):
    """One assertion the drafter wants to make in the memo.

    ``cite_item`` is the 10-K Item the supporting evidence lives in
    (e.g. "1A" for risk factors, "7" for MD&A). ``cite_excerpt`` is a
    short verbatim quote from that Item — the auditor verifies it's
    actually present and that the claim text accurately summarizes it.
    """

    text: str = Field(..., description="The assertion as it will appear in the memo")
    cite_item: str = Field(..., description="10-K Item id, e.g. '1A', '7'")
    cite_excerpt: str = Field(
        ...,
        description="Short verbatim quote from the cited Item (max ~400 chars)",
        max_length=2000,
    )


class Section(BaseModel):
    name: str = Field(..., description="e.g. 'Thesis', 'Financials', 'Risks'")
    body: str = Field(..., description="Connective prose that ties the claims together")
    claims: list[Claim] = Field(default_factory=list)


class Memo(BaseModel):
    ticker: str
    company_name: str
    filing_form: str = Field(..., description="e.g. '10-K'")
    filing_date: str = Field(..., description="ISO-8601 date the filing was submitted")
    report_period: str = Field(..., description="ISO-8601 fiscal period end date")
    sections: list[Section]


class ClaimAudit(BaseModel):
    """Auditor's verdict on a single :class:`Claim`."""

    claim_text: str
    status: ClaimStatus
    reason: str = Field(default="", description="One-line explanation, shown to humans")


class AuditSummary(BaseModel):
    total: int
    fact: int
    inference: int
    unknown: int

    @property
    def unknown_rate(self) -> float:
        return self.unknown / self.total if self.total else 0.0


class AuditedMemo(BaseModel):
    memo: Memo
    audits: list[ClaimAudit]
    summary: AuditSummary

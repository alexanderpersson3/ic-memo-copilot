"""Render an :class:`AuditedMemo` to human-readable Markdown.

The output is what a reviewer reads. Every claim is tagged with its audit
verdict inline (✓ fact / ~ inference / ✗ unknown) so flagged content is
visible without reading the audit table separately.
"""

from __future__ import annotations

from .schema import AuditedMemo, ClaimStatus

_STATUS_GLYPH: dict[ClaimStatus, str] = {
    "fact": "✓",
    "inference": "~",
    "unknown": "✗",
}


def render_markdown(audited: AuditedMemo) -> str:
    m = audited.memo
    s = audited.summary
    audits_by_claim_text = {a.claim_text: a for a in audited.audits}

    lines: list[str] = []
    lines.append(f"# {m.company_name} ({m.ticker}) — Investment Memo")
    lines.append("")
    lines.append(
        f"*Source: {m.filing_form} filed {m.filing_date} for fiscal period ending "
        f"{m.report_period}.*"
    )
    lines.append("")

    # Audit summary banner up top — readers see the risk before the prose.
    lines.append(
        f"**Audit summary** — {s.total} claims · "
        f"✓ {s.fact} fact · ~ {s.inference} inference · ✗ {s.unknown} unknown "
        f"(unknown rate: {s.unknown_rate * 100:.0f}%)"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    for section in m.sections:
        lines.append(f"## {section.name}")
        lines.append("")
        if section.body:
            lines.append(section.body)
            lines.append("")
        if section.claims:
            lines.append("**Claims**")
            for c in section.claims:
                a = audits_by_claim_text.get(c.text)
                glyph = _STATUS_GLYPH.get(a.status, "?") if a else "?"
                lines.append(f"- {glyph} {c.text}")
                lines.append(
                    f"  - *Source: Item {c.cite_item} — \"{c.cite_excerpt[:200]}"
                    + ("…" if len(c.cite_excerpt) > 200 else "")
                    + '"*'
                )
                if a and a.status != "fact" and a.reason:
                    lines.append(f"  - *Audit note: {a.reason}*")
            lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## Audit detail")
    lines.append("")
    lines.append("| # | Status | Claim | Reason |")
    lines.append("|---|--------|-------|--------|")
    for i, a in enumerate(audited.audits, 1):
        glyph = _STATUS_GLYPH.get(a.status, "?")
        # Escape pipes inside cells so the table doesn't break
        safe_text = a.claim_text.replace("|", "\\|")[:120]
        safe_reason = a.reason.replace("|", "\\|")[:120]
        lines.append(f"| {i} | {glyph} {a.status} | {safe_text} | {safe_reason} |")

    return "\n".join(lines) + "\n"

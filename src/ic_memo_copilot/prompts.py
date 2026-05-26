"""Prompt builders for the drafter and the auditor.

Kept in a single file (rather than markdown templates) so the prompts live
next to the parsing code that consumes their outputs — if the JSON shape
changes here, the parser at the call site fails loudly in the same diff.

Both prompts are deliberately concrete: no hedging language, explicit JSON
schema, one worked example per task. LLM evaluation experience: vague
prompts get vague output; tight prompts get parseable output.
"""

from __future__ import annotations

from typing import List

from .chunking import Chunk


# ---------------------------------------------------------------------------
# Drafter
# ---------------------------------------------------------------------------

DEFAULT_MEMO_SECTIONS: List[str] = [
    "Thesis",
    "Business Overview",
    "Financial Highlights",
    "Key Risks",
    "Catalysts",
]


DRAFTER_SYSTEM_INSTRUCTIONS = """\
You are a senior buy-side equity analyst drafting an investment committee \
memo from a single SEC 10-K filing. Your output is judged on three axes, in \
this order of importance:

1. Faithfulness. Every claim you write MUST be directly supported by a \
verbatim excerpt from the filing. No outside knowledge. No prior-year \
recollections. No analyst consensus you remember. If the filing doesn't \
say it, you don't say it.
2. Specificity. Numbers, product names, geographies, regulatory bodies — \
named, exact, traceable. Never write "strong growth" when you can write \
"32% revenue growth driven by Mounjaro and Zepbound".
3. Concision. An IC reader has 10 minutes. Section bodies are 2-4 short \
paragraphs. Claims are one assertion each, not compound sentences.

You will be given the relevant filing chunks tagged by 10-K Item (1, 1A, 7, \
etc.) in your system context. Every claim you emit must cite the Item it \
came from AND quote a short verbatim excerpt (max ~400 chars) from that \
Item's body.

QUOTING DISCIPLINE — read this twice:

A "verbatim excerpt" is a contiguous span of text that appears literally in \
the source. NOT a paraphrase. NOT a reformatted version of multiple lines. \
NOT a synthesized prose summary of a table. If you would not be allowed to \
put it inside quotation marks in a litigation discovery filing, you cannot \
put it in cite_excerpt.

Financial tables in 10-Ks appear in the cleaned text as cell-by-cell \
sequences. Example — the actual cleaned text for an income statement row \
reads:

    Net income 20,640 10,590 95

(label, then 2025 value, then 2024 value, then percent change, all separated \
by single spaces — NO parentheses, NO year labels, NO connecting prose).

WRONG cite_excerpt: "Net income 20,640 (2025) vs 10,590 (2024), Percent Change 95."
WHY: You added "(2025)", "vs", "(2024),", and the word "Percent Change" — \
none of that appears verbatim in the filing. This is a fabricated quote, \
even though the numbers are real.

RIGHT cite_excerpt: "Net income 20,640 10,590 95"
WHY: Exactly the cell sequence as it sits in the cleaned text.

A revenue row in a 10-K table has currency symbols. Keep them. Don't \
drop the "$" because it looks cleaner.

WRONG cite_excerpt: "Revenue 65,179 45,043 45"
WHY: The source reads "Revenue $ 65,179 $ 45,043 45" — you dropped two "$".
RIGHT cite_excerpt: "Revenue $ 65,179 $ 45,043 45"
WHY: Includes every character in the cell sequence, including currency.

ALSO RIGHT: cite_excerpt = "Net income" (just the metric label), with the \
specific values stated in the claim text and verified against the table. \
A short anchor quote is better than an embellished long one.

If you can't find a verbatim string that supports your claim, the claim is \
not allowed — drop it, OR rewrite it to match what's actually quotable.

Output format: a single JSON object. No prose before or after. No markdown \
code fences. Just the JSON, parseable by Python's json.loads.\
"""


DRAFTER_OUTPUT_SCHEMA = """\
{
  "ticker": "<string>",
  "company_name": "<string>",
  "filing_form": "10-K",
  "filing_date": "<YYYY-MM-DD>",
  "report_period": "<YYYY-MM-DD>",
  "sections": [
    {
      "name": "Thesis",
      "body": "<2-4 short paragraphs of synthesis prose>",
      "claims": [
        {
          "text": "<one assertion>",
          "cite_item": "<10-K Item id, e.g. '1A' or '7'>",
          "cite_excerpt": "<short verbatim quote from that Item, max 400 chars>"
        }
      ]
    }
  ]
}\
"""


def format_chunks_for_prompt(chunks: List[Chunk], max_chars_per_chunk: int = 18000) -> str:
    """Serialize chunks into the system context block.

    Each Item gets a clearly delimited section with its id, title, and body
    (truncated to keep total context manageable). The format is unambiguous
    so the drafter can cite Items by id and the auditor can look them up.

    ``max_chars_per_chunk`` defaults to ~4500 tokens per Item. Tuned for a
    pharma 10-K where Item 8 (Financial Statements) alone is 100K+ chars
    and would otherwise blow the context window.
    """
    blocks: List[str] = []
    for c in chunks:
        if not c.item:
            continue
        body = c.body
        truncated_note = ""
        if len(body) > max_chars_per_chunk:
            body = body[:max_chars_per_chunk]
            truncated_note = f"\n[...truncated; full Item is {len(c.body):,} chars]"
        blocks.append(
            f"=== Item {c.item}: {c.title} ===\n{body}{truncated_note}"
        )
    return "\n\n".join(blocks)


def build_drafter_user_prompt(
    ticker: str,
    company_name: str,
    filing_form: str,
    filing_date: str,
    report_period: str,
    sections: List[str] | None = None,
) -> str:
    sections = sections or DEFAULT_MEMO_SECTIONS
    section_list = "\n".join(f"  - {s}" for s in sections)
    return f"""\
Draft an investment committee memo for {company_name} ({ticker}) based on the \
{filing_form} filed {filing_date} for fiscal period ending {report_period}.

Include these sections, in order:
{section_list}

Output JSON conforming exactly to this schema:

{DRAFTER_OUTPUT_SCHEMA}

Remember:
- Every claim cites an Item id from the system context above.
- Every claim quotes a short verbatim excerpt from that Item.
- If you can't find evidence for a claim, leave it out. An incomplete memo \
is acceptable; a fabricated one is not.\
"""


# ---------------------------------------------------------------------------
# Auditor
# ---------------------------------------------------------------------------

AUDITOR_SYSTEM_INSTRUCTIONS = """\
You are an investment committee compliance reviewer. Your only job is to \
verify that each claim in a draft memo is actually supported by the filing \
excerpt it cites.

You will be given the relevant filing chunks tagged by Item id in your \
system context, and a list of claims to audit. For each claim, decide:

- "fact":      The claim is directly stated in the cited Item (or trivially \
restated from it). Numbers match, names match, no inferential leap.
- "inference": The claim follows logically from the cited Item but is \
synthesized or generalized. The connection is reasonable but the Item \
doesn't state the claim verbatim.
- "unknown":   The cited excerpt is not present in the cited Item, OR the \
claim makes a leap the source doesn't support, OR the source contradicts \
the claim.

Output format: a single JSON object with one entry per claim, in the same \
order they were given. No prose before or after.\
"""


AUDITOR_OUTPUT_SCHEMA = """\
{
  "audits": [
    {
      "claim_text": "<echo the claim text verbatim>",
      "status": "fact" | "inference" | "unknown",
      "reason": "<one short sentence explaining the verdict>"
    }
  ]
}\
"""


def build_auditor_user_prompt(claims_for_audit: List[dict]) -> str:
    """Build a single user message asking the auditor to verify a batch of claims.

    ``claims_for_audit`` is a list of dicts each with keys: text, cite_item,
    cite_excerpt. We pass them through verbatim so the model audits exactly
    what the drafter emitted.
    """
    import json

    payload = json.dumps(claims_for_audit, indent=2)
    return f"""\
Audit the following claims against the cited Items in your system context. \
For each claim, return one verdict in the same order.

Claims to audit:
{payload}

Output JSON conforming exactly to this schema:

{AUDITOR_OUTPUT_SCHEMA}\
"""

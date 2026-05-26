# IC Memo Copilot

> Turns filings, transcripts, and macro context into a **citation-first**
> investment memo — with a human-in-the-loop integrity gate that separates fact
> from inference from unknown.

![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-MVP--in--progress-blue)

## Why this matters

Investment committees, PE deal teams, and credit analysts spend enormous hours
turning primary documents into a structured memo: thesis, financials, risks,
catalysts, sources. Most finance-AI demos try to automate this and die in
compliance review, because they hallucinate numbers, invent citations, and blur
the line between what a document *says* and what the model *guessed*.

This copilot is built around the failure mode, not around the demo. Every claim
is traceable to a source span. The output is a memo a human can defend in a room.

## Research basis

- **Loughran & McDonald (2011), *Journal of Finance*** — financial text needs
  finance-specific sentiment; generic NLP lexicons mislabel 10-K language. (Their
  dictionaries are free for academic use; commercial use needs a licence — flagged
  in Data.)
- **Mayew & Venkatachalam (2012), *Journal of Finance*** — managerial tone on
  earnings calls carries price-relevant information.
- **`anthropics/financial-services` (Apache-2.0)** — reference patterns for
  agentic IB / equity-research / PE workflows (Pitch Agent, Earnings Reviewer).
- **Master's thesis to reverse-engineer (surfaced — read & vet next):**
  - S. Yurkevich, *Dictionaries for Financial Texts* (master thesis) —
    [yurkevi.ch](https://yurkevi.ch/data/Dictionaries_for_Financial_Texts.pdf)
  - UTS honours thesis, *Predicting Stock Prices: ML-Driven Sentiment Analysis* of
    earnings calls — [uts.edu.au](https://www.uts.edu.au/globalassets/sites/default/files/2024-01/2023-honours-thesis-jacob-lees.pdf)

  *Math we're stealing:* finance-specific term weighting and how to turn dictionary
  tone into a signal — without mistaking fluent output for correct output. 

- **Frontier to push beyond (2025–2026):** *AlphaAgents — LLM multi-agents for
  equity portfolios* ([arXiv 2508.11152](https://arxiv.org/abs/2508.11152)); *The
  New Quant: LLMs in Financial Prediction & Trading* survey
  ([arXiv 2510.05533](https://arxiv.org/abs/2510.05533)); *FinRobot* equity-research
  agent ([arXiv 2411.08804](https://arxiv.org/abs/2411.08804)). Target: beat a
  single-prompt baseline with an audited multi-agent memo pipeline.

**Hypothesis:** the bottleneck in memo production is not analysis, it's faithful
synthesis under a citation constraint — exactly what a constrained, audited LLM
pipeline can compress from days to minutes.

## Data

| Source | Provides | Cost | License caveat |
|---|---|---|---|
| SEC EDGAR (submissions + XBRL JSON) | Filings, financials | Free, no key | Public domain |
| Earnings-call transcripts | Management tone | Free where available | Source-by-source |
| FRED / Riksbanken / SCB | Macro context | Free | Open |
| Loughran–McDonald dictionaries | Finance sentiment | Free (academic) | **Commercial use needs licence** |

## System design

```mermaid
flowchart LR
    A[EDGAR / transcripts] --> B[Chunk + retrieve]
    B --> C[Draft agent]
    C --> D[Claim audit gate<br/>fact / inference / unknown]
    D --> E[Cited memo + risk matrix]
    D -. fails .-> C
```

## Results

*(MVP target)* Memo-v1 benchmarked against a manual analyst template: coverage of
required sections, citation accuracy, and reviewer time saved.

## Risks & limitations

Hallucinated figures · stale filings · transcript availability · sentiment-lexicon
licensing · over-trust of fluent output. The integrity gate is the mitigation, not
an afterthought.

## What I'd build next for a real firm

1. Connector to the firm's DMS / data room with entitlement-aware retrieval.
2. Versioned memos with diff-tracking across quarters.
3. Reviewer feedback loop that tightens the claim-audit thresholds over time.

## Reproducibility

```bash
pip install -r requirements.txt
cp .env.example .env   # add ANTHROPIC_API_KEY
python -m ic_memo_copilot --ticker AAPL --filing 10-K
pytest
```

---

*Built to the standards in [`PORTFOLIO_POLICY.md`](../PORTFOLIO_POLICY.md).*

"""Command-line entry point for ic-memo-copilot.

Usage::

    ic-memo --ticker LLY --filing 10-K
    ic-memo --ticker LLY --offline      # uses bundled data/sample/

Reads ``ANTHROPIC_API_KEY`` and ``SEC_EDGAR_USER_AGENT`` from the
environment (load a .env via ``dotenv`` if present).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .auditor import Auditor
from .drafter import Drafter
from .edgar import EdgarClient
from .pipeline import run_pipeline
from .renderer import render_markdown


@click.command()
@click.option("--ticker", required=True, help="Ticker symbol, e.g. LLY")
@click.option("--filing", default="10-K", show_default=True, help="SEC form to draft from")
@click.option(
    "--offline/--online",
    default=False,
    help="Use bundled cache in data/sample/ (no network or API calls beyond LLM)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write Markdown here (default: stdout)",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False),
    default="data/sample",
    show_default=True,
    help="Where to read/write EDGAR caches",
)
@click.option(
    "--items",
    default=None,
    help="Comma-separated 10-K Items to include (default: 1,1A,1C,3,7,7A)",
)
@click.option("--verbose", "-v", is_flag=True, help="Log usage and timing to stderr")
@click.version_option(__version__, prog_name="ic-memo")
def main(
    ticker: str,
    filing: str,
    offline: bool,
    output: Optional[str],
    cache_dir: str,
    items: Optional[str],
    verbose: bool,
) -> None:
    """Draft a citation-first investment memo from a SEC filing."""
    # Load .env if present (no-op if dotenv isn't installed)
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    # Import lazily so a missing anthropic key only matters when we draft.
    import anthropic

    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError as exc:
        click.echo(f"error: failed to build Anthropic client: {exc}", err=True)
        sys.exit(2)

    edgar = EdgarClient(offline=offline, cache_dir=Path(cache_dir)) if offline else EdgarClient(cache_dir=Path(cache_dir))
    drafter = Drafter(client=client)
    auditor = Auditor(client=client)

    items_list = [s.strip() for s in items.split(",")] if items else None

    try:
        audited = run_pipeline(
            ticker=ticker,
            form=filing,
            edgar_client=edgar,
            drafter=drafter,
            auditor=auditor,
            items_for_memo=items_list,
        )
    except Exception as exc:
        click.echo(f"error: pipeline failed: {exc}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)

    md = render_markdown(audited)
    if output:
        Path(output).write_text(md)
        click.echo(f"wrote {output} ({audited.summary.total} claims, "
                   f"{audited.summary.unknown} flagged unknown)", err=True)
    else:
        click.echo(md)


if __name__ == "__main__":
    main()

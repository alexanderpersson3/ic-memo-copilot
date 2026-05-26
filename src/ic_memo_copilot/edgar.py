"""SEC EDGAR fetcher.

Two endpoints do most of the work:

* ``https://www.sec.gov/files/company_tickers.json``
      Static ticker -> CIK map (small, refreshed by SEC daily-ish).
* ``https://data.sec.gov/submissions/CIK{cik10}.json``
      Per-company filing index. The ``filings.recent`` block has the last
      ~1000 filings; older ones live in paginated ``filings.files[]`` —
      not needed for an MVP memo over the latest 10-K.

The bytes of a filing live at::

    https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dashes}/{primaryDocument}

Note the CIK is **unpadded** in the Archives URL but **10-digit zero-padded**
in the submissions endpoint. That asymmetry is the most common bug; the
:class:`Filing` model owns the URL derivation so callers can't get it wrong.

SEC's fair-access policy requires a real ``User-Agent`` (name + email). We
read it from ``SEC_EDGAR_USER_AGENT`` and fail closed if it's missing — a
silent default would get the user throttled the first time they ran this
against a serious workload.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import requests
from pydantic import BaseModel, Field, computed_field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — endpoints are SEC-stable; bump deliberately if SEC changes them.
# ---------------------------------------------------------------------------

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik10}.json"
ARCHIVES_URL_TMPL = (
    "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{document}"
)

DEFAULT_TIMEOUT_S = 30


class EdgarError(RuntimeError):
    """Anything that goes wrong talking to EDGAR. Carries enough context to
    debug from the message alone — no need to re-raise for context."""


# ---------------------------------------------------------------------------
# User-agent: fail closed
# ---------------------------------------------------------------------------


def require_user_agent() -> str:
    """Return the SEC User-Agent string, raising if it's not set.

    SEC throttles aggressively without a valid UA. We refuse to make a
    request without one rather than hand the user an opaque 403 later.
    """
    ua = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
    if not ua:
        raise EdgarError(
            "SEC_EDGAR_USER_AGENT is not set. SEC's fair-access policy requires "
            "every requester to identify themselves. Set it to e.g. "
            "'Your Name your.email@example.com' in your .env."
        )
    return ua


# ---------------------------------------------------------------------------
# Domain model
# ---------------------------------------------------------------------------


class Filing(BaseModel):
    """One filing as it appears in EDGAR's submissions JSON.

    All fields are exactly what EDGAR returns, except ``cik`` which we
    normalize to the 10-digit zero-padded form used by the submissions
    endpoint. ``primary_document_url`` is derived (un-padded CIK in the path)
    so URL construction lives in exactly one place.
    """

    cik: str = Field(..., description="10-digit zero-padded CIK, e.g. '0000059478'")
    accession: str = Field(..., description="e.g. '0000059478-26-000013'")
    form: str = Field(..., description="e.g. '10-K', '10-Q', '8-K'")
    filing_date: str = Field(..., description="ISO-8601 date the filing was submitted")
    report_date: str = Field(..., description="ISO-8601 date the filing reports on")
    primary_document: str = Field(..., description="Filename of the main HTML/PDF")

    @computed_field  # type: ignore[misc]
    @property
    def primary_document_url(self) -> str:
        # Archives uses the int CIK and the accession with dashes stripped.
        cik_int = int(self.cik)
        accession_nodash = self.accession.replace("-", "")
        return ARCHIVES_URL_TMPL.format(
            cik_int=cik_int,
            accession_nodash=accession_nodash,
            document=self.primary_document,
        )


# ---------------------------------------------------------------------------
# Ticker -> CIK
# ---------------------------------------------------------------------------


def _build_session(user_agent: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent, "Accept": "application/json"})
    return s


def cik_from_ticker(ticker: str, session: Optional[requests.Session] = None) -> str:
    """Resolve a ticker symbol to its 10-digit zero-padded CIK.

    Hits the company_tickers.json endpoint (small, ~600KB). Case-insensitive
    on the ticker. Raises :class:`EdgarError` if the ticker isn't found.
    """
    if session is None:
        session = _build_session(require_user_agent())

    resp = session.get(TICKER_MAP_URL, timeout=DEFAULT_TIMEOUT_S)
    if resp.status_code != 200:
        raise EdgarError(
            f"EDGAR ticker map returned HTTP {resp.status_code}: "
            f"{getattr(resp, 'text', '')[:200]}"
        )
    table = resp.json()
    target = ticker.upper().strip()
    for row in table.values():
        if row.get("ticker", "").upper() == target:
            return f"{int(row['cik_str']):010d}"
    raise EdgarError(f"Ticker {ticker!r} not found in SEC company_tickers map")


# ---------------------------------------------------------------------------
# Submissions: list filings for a company
# ---------------------------------------------------------------------------


class EdgarClient:
    """Thin wrapper over the EDGAR endpoints we actually use.

    Two modes:

    * **Online** (default): construct a :class:`requests.Session` lazily and
      hit data.sec.gov. Every successful submissions fetch is written to
      ``cache_dir`` so the next run can be offline.
    * **Offline** (``offline=True``): refuse to construct a session; load
      everything from ``cache_dir``. Set ``cache_dir`` explicitly in this
      mode so misconfiguration crashes loudly instead of silently 404ing.
    """

    def __init__(
        self,
        session: Optional[requests.Session] = None,
        offline: bool = False,
        cache_dir: Optional[Path] = None,
    ):
        if offline and session is not None:
            raise EdgarError("offline=True is incompatible with an explicit session")
        self._offline = offline
        self._cache_dir = Path(cache_dir) if cache_dir else None

        if offline:
            self._session: Optional[requests.Session] = None
            if self._cache_dir is None or not self._cache_dir.exists():
                raise EdgarError(
                    "offline=True requires a cache_dir pointing at cached submissions JSONs"
                )
        else:
            self._session = session  # may still be None; built on first use

    # -- internal --------------------------------------------------------

    def _ensure_session(self) -> requests.Session:
        if self._session is None:
            self._session = _build_session(require_user_agent())
        return self._session

    def _load_submissions(self, cik: str) -> dict:
        """Load the submissions JSON for ``cik``, online or offline."""
        if self._offline:
            assert self._cache_dir is not None  # narrowed by __init__
            cached = self._cache_dir / f"CIK{cik}_submissions.json"
            if not cached.exists():
                raise EdgarError(f"Offline mode: no cached submissions at {cached}")
            return json.loads(cached.read_text())

        url = SUBMISSIONS_URL_TMPL.format(cik10=cik)
        resp = self._ensure_session().get(url, timeout=DEFAULT_TIMEOUT_S)
        if resp.status_code != 200:
            raise EdgarError(
                f"EDGAR submissions endpoint returned HTTP {resp.status_code} for {url}"
            )
        data = resp.json()

        # Best-effort cache write — failure here shouldn't break the call.
        if self._cache_dir is not None:
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                (self._cache_dir / f"CIK{cik}_submissions.json").write_text(
                    json.dumps(data)
                )
            except OSError as exc:
                logger.warning("Failed to cache submissions for %s: %s", cik, exc)

        return data

    # -- public ----------------------------------------------------------

    def fetch_filings(self, cik: str, form: str) -> list[Filing]:
        """Return all filings for ``cik`` of the given ``form`` (e.g. '10-K').

        Looks only at the ``filings.recent`` block (last ~1000 filings) —
        sufficient for an MVP that operates on recent annual reports. Older
        filings would require walking ``filings.files[]`` pagination.

        Results are sorted newest-first by ``filing_date``.
        """
        data = self._load_submissions(cik)
        recent = data.get("filings", {}).get("recent", {})

        accessions = recent.get("accessionNumber", [])
        forms = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_docs = recent.get("primaryDocument", [])

        results: list[Filing] = []
        for i, f in enumerate(forms):
            if f != form:
                continue
            results.append(
                Filing(
                    cik=cik,
                    accession=accessions[i],
                    form=f,
                    filing_date=filing_dates[i],
                    report_date=report_dates[i] if i < len(report_dates) else "",
                    primary_document=primary_docs[i],
                )
            )

        results.sort(key=lambda r: r.filing_date, reverse=True)
        return results

    def fetch_latest(self, cik: str, form: str) -> Filing:
        """Convenience: the newest filing of ``form``, or raise if none exist."""
        filings = self.fetch_filings(cik=cik, form=form)
        if not filings:
            raise EdgarError(f"No filings of form {form!r} found for CIK {cik}")
        return filings[0]

    # -- documents -------------------------------------------------------

    def _document_cache_path(self, filing: "Filing") -> Optional[Path]:
        """Where on disk a fetched primary document lives.

        Returns None if no cache_dir is configured. Layout deliberately
        prefixes with the dash-stripped accession so the same primary-doc
        filename across multiple filings doesn't collide.
        """
        if self._cache_dir is None:
            return None
        nodash = filing.accession.replace("-", "")
        return self._cache_dir / f"{nodash}_{filing.primary_document}"

    def fetch_document(self, filing: "Filing") -> str:
        """Fetch the filing's primary HTML document, caching it if possible.

        In offline mode, reads from cache or raises ``EdgarError``. In
        online mode, GETs the Archives URL, writes the body to cache
        (best-effort), and returns it.
        """
        cache_path = self._document_cache_path(filing)

        if self._offline:
            if cache_path is None or not cache_path.exists():
                raise EdgarError(
                    f"Offline mode: no cached document at {cache_path}"
                )
            return cache_path.read_text()

        url = filing.primary_document_url
        resp = self._ensure_session().get(url, timeout=DEFAULT_TIMEOUT_S)
        if resp.status_code != 200:
            raise EdgarError(
                f"EDGAR document endpoint returned HTTP {resp.status_code} for {url}"
            )
        body = resp.text

        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(body)
            except OSError as exc:
                logger.warning("Failed to cache document for %s: %s", filing.accession, exc)

        return body

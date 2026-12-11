"""NASDAQ-100 constituent lookup."""
from __future__ import annotations

import requests
import pandas as pd

_WIKI_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; minervini-screener/1.0)"}

# Small fallback list used only if the live fetch fails (e.g. offline run).
_FALLBACK_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "AVGO", "TSLA",
    "COST", "NFLX", "AMD", "PEP", "ADBE", "CSCO", "TMUS", "LIN", "QCOM",
    "INTU", "TXN", "AMGN", "AMAT", "HON", "BKNG", "ISRG", "VRTX", "SBUX",
    "MU", "ADI", "LRCX", "GILD", "PANW", "REGN", "MDLZ", "PYPL", "SNPS",
]


def get_nasdaq100_tickers() -> list[str]:
    """Return the current NASDAQ-100 constituents by scraping Wikipedia.

    Falls back to a small static list if the page layout changes or the
    network request fails, so the screener degrades rather than crashing.
    """
    try:
        html = requests.get(_WIKI_URL, headers=_HEADERS, timeout=15).text
        tables = pd.read_html(html)
        for table in tables:
            cols = {str(c).strip().lower() for c in table.columns}
            ticker_col = None
            for candidate in ("ticker", "symbol"):
                if candidate in cols:
                    ticker_col = candidate
                    break
            if ticker_col is None:
                continue
            col_name = next(c for c in table.columns if str(c).strip().lower() == ticker_col)
            tickers = (
                table[col_name]
                .astype(str)
                .str.strip()
                .str.replace(".", "-", regex=False)  # yfinance uses '-' for class shares (e.g. BRK-B)
                .tolist()
            )
            tickers = sorted({t for t in tickers if t and t.upper() != "NAN"})
            if len(tickers) >= 90:
                return tickers
    except Exception:
        pass
    return sorted(_FALLBACK_TICKERS)

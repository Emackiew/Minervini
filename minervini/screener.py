"""Screen the NASDAQ-100 universe for Minervini Trend Template compliance,
ranked by IBD-style Relative Strength."""
from __future__ import annotations

from dataclasses import dataclass

from .rs_rank import raw_rs_score, rs_ratings_from_scores
from .trend_template import evaluate_trend_template, fetch_price_history
from .universe import get_nasdaq100_tickers

MIN_RS_RATING = 70  # Minervini's stated floor; 80-90+ is "high conviction"


@dataclass
class ScreenResult:
    ticker: str
    trend_ok: bool
    rs_rating: int | None
    metrics: dict
    criteria: dict


def screen_universe(tickers: list[str] | None = None, min_rs_rating: int = MIN_RS_RATING,
                     progress: bool = True) -> list[ScreenResult]:
    tickers = tickers or get_nasdaq100_tickers()

    histories: dict[str, object] = {}
    raw_scores: dict[str, float] = {}
    trend_results = {}

    for i, ticker in enumerate(tickers, start=1):
        if progress:
            print(f"[{i}/{len(tickers)}] fetching {ticker}...", flush=True)
        df = fetch_price_history(ticker)
        histories[ticker] = df
        trend_results[ticker] = evaluate_trend_template(ticker, df)
        if df is not None:
            score = raw_rs_score(df["Close"])
            if score is not None:
                raw_scores[ticker] = score

    rs_ratings = rs_ratings_from_scores(raw_scores)

    results = []
    for ticker in tickers:
        tr = trend_results[ticker]
        rating = rs_ratings.get(ticker)
        trend_ok = tr.ok and rating is not None and rating >= min_rs_rating
        results.append(ScreenResult(
            ticker=ticker,
            trend_ok=trend_ok,
            rs_rating=rating,
            metrics=tr.metrics,
            criteria=tr.criteria,
        ))

    # Strongest RS first among qualifiers; keep the rest for visibility/debugging.
    results.sort(key=lambda r: (r.trend_ok, r.rs_rating or -1), reverse=True)
    return results


def top_candidate(results: list[ScreenResult]) -> ScreenResult | None:
    qualifiers = [r for r in results if r.trend_ok]
    if not qualifiers:
        return None
    return max(qualifiers, key=lambda r: r.rs_rating or -1)

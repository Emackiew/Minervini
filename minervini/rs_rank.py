"""IBD-style Relative Strength (RS) Rating, approximated.

IBD's RS Rating weights the most recent quarter's price performance most
heavily, then blends in the prior three quarters, and finally converts the
raw score to a 1-99 percentile rank against a reference universe (IBD uses
the whole market; here we rank within the NASDAQ-100 universe being
screened, which is what criterion #8 of the Trend Template needs).

Raw score = 0.4*Q1 + 0.2*Q2 + 0.2*Q3 + 0.2*Q4
  Q1 = most recent ~63 trading day (1 quarter) return
  Q2..Q4 = the three preceding quarters
"""
from __future__ import annotations

import pandas as pd

_QTR = 63  # ~63 trading days per quarter


def raw_rs_score(close: pd.Series) -> float | None:
    """Weighted multi-quarter return. Requires ~252+ trading days of history."""
    if len(close) < 4 * _QTR + 1:
        return None

    def ret(a_idx: int, b_idx: int) -> float:
        a, b = close.iloc[a_idx], close.iloc[b_idx]
        return (a / b - 1.0) if b else 0.0

    q1 = ret(-1, -_QTR - 1)
    q2 = ret(-_QTR - 1, -2 * _QTR - 1)
    q3 = ret(-2 * _QTR - 1, -3 * _QTR - 1)
    q4 = ret(-3 * _QTR - 1, -4 * _QTR - 1)

    return 0.4 * q1 + 0.2 * q2 + 0.2 * q3 + 0.2 * q4


def rs_ratings_from_scores(scores: dict[str, float]) -> dict[str, int]:
    """Convert raw scores to a 1-99 percentile RS Rating within the universe."""
    if not scores:
        return {}
    series = pd.Series(scores).sort_values()
    n = len(series)
    ratings = {}
    for rank, (ticker, _) in enumerate(series.items(), start=1):
        percentile = rank / n
        ratings[ticker] = max(1, min(99, round(percentile * 99)))
    return ratings

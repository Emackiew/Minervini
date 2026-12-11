"""Mark Minervini's Trend Template (SEPA methodology, 'Trade Like a Stock
Market Wizard') implemented against daily price history from yfinance.

The eight classic criteria:
  1. Price > 150-day SMA and > 200-day SMA
  2. 150-day SMA > 200-day SMA
  3. 200-day SMA has been trending up for at least 1 month
  4. 50-day SMA > 150-day SMA and > 200-day SMA
  5. Price > 50-day SMA
  6. Price is at least 25% above the 52-week low
  7. Price is within 25% of the 52-week high
  8. RS Rating >= 70 (ideally 80-90+) -- computed separately in rs_rank.py
     and merged in by the screener, since it requires the full universe.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

MIN_HISTORY_DAYS = 252  # need ~1yr+ of daily bars for 200sma trend + 52w range


@dataclass
class TrendTemplateResult:
    ticker: str
    ok: bool
    criteria: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    reason: str = ""


def _pct_above(a: float, b: float) -> float:
    return (a / b - 1.0) * 100.0 if b else float("nan")


def fetch_price_history(ticker: str, period: str = "18mo") -> pd.DataFrame | None:
    df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty or len(df) < MIN_HISTORY_DAYS:
        return None
    return df


def evaluate_trend_template(ticker: str, df: pd.DataFrame | None = None) -> TrendTemplateResult:
    if df is None:
        df = fetch_price_history(ticker)
    if df is None:
        return TrendTemplateResult(ticker, ok=False, reason="insufficient price history")

    close = df["Close"]
    price = float(close.iloc[-1])

    sma50 = close.rolling(50).mean()
    sma150 = close.rolling(150).mean()
    sma200 = close.rolling(200).mean()

    if any(s.iloc[-1] != s.iloc[-1] for s in (sma50, sma150, sma200)):  # NaN check
        return TrendTemplateResult(ticker, ok=False, reason="not enough history for 200d SMA")

    sma50_now, sma150_now, sma200_now = sma50.iloc[-1], sma150.iloc[-1], sma200.iloc[-1]

    # 200d SMA trending up: compare today's value to ~1 month (21 trading days) ago
    sma200_1mo_ago = sma200.iloc[-21]
    sma200_trending_up = sma200_now > sma200_1mo_ago

    low_52w = float(close.tail(252).min())
    high_52w = float(close.tail(252).max())

    criteria = {
        "price_above_sma150_and_sma200": price > sma150_now and price > sma200_now,
        "sma150_above_sma200": sma150_now > sma200_now,
        "sma200_trending_up_1mo": sma200_trending_up,
        "sma50_above_sma150_and_sma200": sma50_now > sma150_now and sma50_now > sma200_now,
        "price_above_sma50": price > sma50_now,
        "price_25pct_above_52w_low": _pct_above(price, low_52w) >= 25.0,
        "price_within_25pct_of_52w_high": _pct_above(high_52w, price) <= 25.0,
    }

    ok = all(criteria.values())

    metrics = {
        "price": round(price, 2),
        "sma50": round(float(sma50_now), 2),
        "sma150": round(float(sma150_now), 2),
        "sma200": round(float(sma200_now), 2),
        "low_52w": round(low_52w, 2),
        "high_52w": round(high_52w, 2),
        "pct_above_52w_low": round(_pct_above(price, low_52w), 1),
        "pct_below_52w_high": round(_pct_above(high_52w, price), 1),
    }

    return TrendTemplateResult(ticker, ok=ok, criteria=criteria, metrics=metrics)

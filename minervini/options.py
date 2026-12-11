"""Robinhood-backed option selection: liquid, IV-gated, high-conviction
directional call for a stock that has already cleared the Trend Template
and is the strongest-RS name in the qualifying set.

Robinhood does not expose historical IV through robin_stocks, so IV Rank is
approximated against the underlying's own trailing realized-volatility
distribution (21-day rolling annualized realized vol, trailing 1yr, from
yfinance). This answers the same question IV Rank is meant to answer --
"is current option pricing cheap or rich relative to this stock's own
recent vol regime?" -- without needing a paid historical-IV feed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import robin_stocks.robinhood as rh
import yfinance as yf

# --- tunable selection parameters -------------------------------------------------

MIN_DTE = 45
MAX_DTE = 120
TARGET_DTE = 75

TARGET_DELTA = 0.70          # deep-ish ITM: directional exposure, less theta/IV drag
DELTA_TOLERANCE = 0.20

MIN_OPEN_INTEREST = 500
MIN_VOLUME = 50
MAX_BID_ASK_SPREAD_PCT = 10.0  # (ask-bid)/mid, as a percentage

IV_RANK_MIN = 20.0            # gate: skip if premium looks too cheap (no vol edge priced in)
IV_RANK_MAX = 65.0            # gate: skip if premium looks too rich (crush risk after any move)


@dataclass
class OptionPick:
    ticker: str
    ok: bool
    reason: str = ""
    contract: dict = field(default_factory=dict)
    iv_rank: float | None = None
    candidates_considered: int = 0


def rh_login() -> bool:
    """Log in to Robinhood using credentials from the environment.

    Expects ROBINHOOD_USERNAME / ROBINHOOD_PASSWORD, and optionally
    ROBINHOOD_MFA_CODE for accounts with app-based 2FA (robin_stocks will
    otherwise prompt for an SMS/authenticator code interactively).
    """
    username = os.environ.get("ROBINHOOD_USERNAME")
    password = os.environ.get("ROBINHOOD_PASSWORD")
    if not username or not password:
        raise RuntimeError(
            "Set ROBINHOOD_USERNAME and ROBINHOOD_PASSWORD environment variables "
            "before connecting to Robinhood."
        )
    mfa_code = os.environ.get("ROBINHOOD_MFA_CODE")
    rh.login(username=username, password=password, mfa_code=mfa_code)
    return True


def _trailing_realized_vol_series(ticker: str) -> pd.Series | None:
    df = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=True)
    if df is None or df.empty or len(df) < 40:
        return None
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    realized_vol = log_ret.rolling(21).std() * np.sqrt(252) * 100.0
    return realized_vol.dropna()


def _iv_rank(ticker: str, current_iv_pct: float) -> float | None:
    series = _trailing_realized_vol_series(ticker)
    if series is None or series.empty:
        return None
    lo, hi = float(series.min()), float(series.max())
    if hi <= lo:
        return None
    rank = (current_iv_pct - lo) / (hi - lo) * 100.0
    return max(0.0, min(100.0, rank))


def _pick_expiration(ticker: str) -> str | None:
    chains = rh.options.get_chains(ticker)
    if not chains:
        return None
    expirations = chains.get("expiration_dates", [])
    today = datetime.utcnow().date()
    best, best_diff = None, None
    for exp in expirations:
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        if dte < MIN_DTE or dte > MAX_DTE:
            continue
        diff = abs(dte - TARGET_DTE)
        if best_diff is None or diff < best_diff:
            best, best_diff = exp, diff
    return best


def select_option(ticker: str) -> OptionPick:
    try:
        expiration = _pick_expiration(ticker)
    except Exception as exc:  # robin_stocks raises on auth/network issues
        return OptionPick(ticker, ok=False, reason=f"could not load option chain: {exc}")

    if not expiration:
        return OptionPick(ticker, ok=False, reason=f"no expiration in {MIN_DTE}-{MAX_DTE} DTE window")

    strikes_meta = rh.options.find_options_by_expiration(ticker, expirationDate=expiration, optionType="call")
    if not strikes_meta:
        return OptionPick(ticker, ok=False, reason="no call contracts returned for chosen expiration")

    candidates = []
    for meta in strikes_meta:
        strike = meta.get("strike_price")
        if strike is None:
            continue
        md_list = rh.options.get_option_market_data(ticker, expiration, strike, "call")
        if not md_list:
            continue
        md = md_list[0] if isinstance(md_list, list) else md_list
        try:
            bid = float(md.get("bid_price") or 0)
            ask = float(md.get("ask_price") or 0)
            delta = float(md.get("delta") or 0)
            iv = float(md.get("implied_volatility") or 0) * 100.0
            oi = int(float(md.get("open_interest") or 0))
            volume = int(float(md.get("volume") or 0))
        except (TypeError, ValueError):
            continue

        if bid <= 0 or ask <= 0:
            continue
        mid = (bid + ask) / 2.0
        spread_pct = (ask - bid) / mid * 100.0 if mid else float("inf")

        candidates.append({
            "strike": float(strike),
            "expiration": expiration,
            "bid": bid,
            "ask": ask,
            "mid": round(mid, 2),
            "spread_pct": round(spread_pct, 2),
            "delta": delta,
            "iv_pct": round(iv, 2),
            "open_interest": oi,
            "volume": volume,
        })

    if not candidates:
        return OptionPick(ticker, ok=False, reason="no option market data returned for any strike")

    liquid = [
        c for c in candidates
        if c["open_interest"] >= MIN_OPEN_INTEREST
        and c["volume"] >= MIN_VOLUME
        and c["spread_pct"] <= MAX_BID_ASK_SPREAD_PCT
    ]
    if not liquid:
        return OptionPick(ticker, ok=False, reason="no strikes cleared the liquidity filter",
                           candidates_considered=len(candidates))

    gated = []
    for c in liquid:
        rank = _iv_rank(ticker, c["iv_pct"])
        c["iv_rank"] = round(rank, 1) if rank is not None else None
        if rank is not None and IV_RANK_MIN <= rank <= IV_RANK_MAX:
            gated.append(c)

    pool = gated if gated else liquid  # fall back to liquid-only if IV history unavailable
    best = min(pool, key=lambda c: abs(c["delta"] - TARGET_DELTA) if c["delta"] else 1.0)

    return OptionPick(
        ticker=ticker,
        ok=True,
        contract=best,
        iv_rank=best.get("iv_rank"),
        candidates_considered=len(candidates),
        reason="" if gated else "no strike fell inside the IV Rank gate; picked best liquid strike by delta instead",
    )

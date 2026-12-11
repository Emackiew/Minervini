#!/usr/bin/env python3
"""
4-regime QQQ rotation backtest: SPMO / TQQQ / cash / SQQQ.

Signals come only from QQQ daily closes, VIX and VIX3M. A signal at day t's
close trades at day t+1's open. Every indicator uses data up to and including
day t only (no look-ahead, no repainting).

Usage:
    python regime_backtest.py                 # full run, writes outputs to ./output
    python regime_backtest.py --refresh       # re-download data from Yahoo Finance
    python regime_backtest.py --no-sensitivity

Outputs (in OUT_DIR):
    regime_backtest_report.html   self-contained report, charts first
    daily_regimes.csv             real-ETF period, both SQQQ exit variants
    daily_regimes_extended.csv    2000+ synthetic period
    trades.csv                    every execution (real-ETF period, both variants)
    sqqq_trades.csv               SQQQ sleeve round trips, every run
This is research, not investment advice.
"""
from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import os
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

# =============================================================================
# CONFIG: every tunable lives here
# =============================================================================
@dataclass(frozen=True)
class Config:
    # --- Trend / regime signals (QQQ) ---
    sma_fast: int = 50
    sma_slow: int = 200
    slope_lookback: int = 20          # 200D "rising" = today's 200D > 200D 20 days ago
    high_lookback: int = 252          # rolling closing high window
    # Risk-on
    riskon_vix_cap: float = 20.0      # VIX < this
    term_ratio_cap: float = 1.0       # VIX/VIX3M < this for risk-on, > this for crash
    # Correction
    correction_dd: float = 0.08       # QQQ >= 8% below 252D high
    # Crash
    crash_dd: float = 0.20
    crash_vix: float = 30.0
    # Recovery
    vix_avg_len: int = 10             # VIX < its own 10D average
    # State machine
    confirm_days: int = 3             # consecutive closes a new regime must hold
    min_hold_days: int = 10           # only for moves toward more risk
    # --- SQQQ sleeve ---
    sqqq_weight: float = 0.5
    sqqq_sma_len: int = 10            # Variant A: SQQQ close < its 10D SMA
    qqq_ema_len: int = 10             # Variant B: QQQ close > its 10D EMA
    sqqq_vix_retrace: float = 0.20    # exit when VIX is 20% off its peak since crash entry
    sqqq_max_hold: int = 20           # trading days
    sqqq_allow_reentry: bool = False  # TUNABLE (not optimised): re-enter within one crash episode
    # --- Execution ---
    slippage_bps: float = 5.0         # per side
    drift_band: float = 0.05          # rebalance if any holding drifts > 5pp from target
    use_tbill: bool = True            # cash earns ^IRX; False = 0% cash
    # --- Synthetic instruments (extended run) ---
    tqqq_er: float = 0.0086
    sqqq_er: float = 0.0095


CFG = Config()

REAL_START = "2015-10-14"   # SPMO listed 2015-10-12; first two days are stale zero-volume prints
EXT_START = "2000-01-03"
DATA_START = "1990-01-01"
TICKERS = ["QQQ", "TQQQ", "SQQQ", "SPMO", "SPY", "UPRO", "^VIX", "^VIX3M", "^VXV", "^IRX"]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")
CACHE = os.path.join(HERE, "data_cache.pkl")
RH_SPOTCHECK = os.path.join(HERE, "robinhood_spotcheck.json")

REGIMES = ["Risk-on", "Recovery", "Correction", "Crash"]
REGIME_COLORS = {"Risk-on": "#2e9e5b", "Recovery": "#8cc7e8", "Correction": "#f2b134", "Crash": "#d9534f"}

# Crisis windows: fixed reporting windows only, never used to tune anything.
CRISES = [
    ("2000-02 dot-com bust", "2000-03-10", "2002-10-09"),
    ("2008 GFC", "2007-10-31", "2009-03-09"),
    ("Q4 2018", "2018-10-01", "2018-12-31"),
    ("Feb-Mar 2020", "2020-02-19", "2020-03-31"),
    ("2022 bear", "2022-01-01", "2022-12-31"),
    ("2025 drawdown (Feb 19 - Apr 30)", "2025-02-19", "2025-04-30"),
    ("Oct-Nov 2026", "2026-10-01", "2026-11-30"),
]

SENSITIVITY = {
    "confirm_days": [2, 3, 5],
    "riskon_vix_cap": [18.0, 20.0, 22.0],
    "crash_vix": [25.0, 30.0, 35.0],
    "correction_dd": [0.06, 0.08, 0.10],
}


# =============================================================================
# DATA
# =============================================================================
def load_raw(refresh: bool = False) -> pd.DataFrame:
    if os.path.exists(CACHE) and not refresh:
        return pd.read_pickle(CACHE)
    import yfinance as yf
    raw = yf.download(TICKERS, start=DATA_START, progress=False, auto_adjust=False, actions=False)
    raw.to_pickle(CACHE)
    return raw


def drop_incomplete_today(raw: pd.DataFrame) -> pd.DataFrame:
    """If the last bar is today's and the US session hasn't closed, drop it (no partial bars)."""
    now_et = pd.Timestamp.now(tz="America/New_York")
    last = raw.index[-1]
    if last.date() == now_et.date() and (now_et.hour, now_et.minute) < (16, 15):
        return raw.iloc[:-1]
    return raw


@dataclass
class Market:
    idx: pd.DatetimeIndex
    qqq_close: pd.Series           # split-adjusted close (signal series, like a chart)
    vix: pd.Series
    vix3m: pd.Series               # NaN before ~2006 -> term-structure test skipped
    rf_annual: pd.Series           # ^IRX / 100
    # For each tradable: adjusted (split+dividend) close and open, plus split-adj close for signals
    adj_close: dict = field(default_factory=dict)
    adj_open: dict = field(default_factory=dict)
    sig_close: dict = field(default_factory=dict)


def build_market(raw: pd.DataFrame) -> tuple[Market, dict]:
    notes = {}
    close, adjc, opn = raw["Close"], raw["Adj Close"], raw["Open"]
    idx = close["QQQ"].dropna().index
    def s(df, t):
        return df[t].reindex(idx)

    vix3m = s(close, "^VIX3M")
    if vix3m.dropna().empty and "^VXV" in close:
        vix3m = s(close, "^VXV")
        notes["vix3m"] = "^VIX3M empty, used ^VXV"
    vix3m = vix3m.ffill(limit=5)
    first_v3m = vix3m.first_valid_index()
    vix3m[vix3m.index < first_v3m] = np.nan
    notes["vix3m_start"] = str(first_v3m.date())

    m = Market(idx=idx, qqq_close=s(close, "QQQ"), vix=s(close, "^VIX").ffill(limit=5),
               vix3m=vix3m, rf_annual=(s(close, "^IRX").ffill() / 100.0).fillna(0.0))
    for t in ["QQQ", "TQQQ", "SQQQ", "SPMO", "SPY"]:
        c, ac, o = s(close, t), s(adjc, t), s(opn, t)
        factor = ac / c                      # dividend adjustment factor for that day
        ao = o * factor
        ao = ao.where(o > 0, ac.shift(1))    # bad/zero opens -> previous adj close
        m.adj_close[t], m.adj_open[t], m.sig_close[t] = ac, ao, c
    return m, notes


def synth_leveraged(m: Market, lev: float, er: float, financing_mult: float, rf_credit: float):
    """Daily-reset leveraged series built from QQQ.
    close_t = close_{t-1} * (1 + lev*r_cc - (er + financing_mult*rf)/252 + rf_credit*rf/252)
    open_t  = close_{t-1} * (1 + lev*r_overnight)           (fees accrue at the close)
    rf is the prior day's ^IRX."""
    qc, qo = m.adj_close["QQQ"], m.adj_open["QQQ"]
    r_cc = qc.pct_change()
    r_on = qo / qc.shift(1) - 1
    rf = m.rf_annual.shift(1).fillna(0.0)
    daily = lev * r_cc - (er + financing_mult * rf) / 252 + rf_credit * rf / 252
    c = (1 + daily.fillna(0.0)).cumprod() * 100.0
    o = c.shift(1) * (1 + lev * r_on)
    o.iloc[0] = c.iloc[0]
    return c, o


def splice(primary_c, primary_o, proxy_c, proxy_o):
    """Chain returns: proxy before primary exists, primary afterwards."""
    use_primary = primary_c.notna() & primary_c.shift(1).notna()
    r_c = np.where(use_primary, primary_c / primary_c.shift(1), proxy_c / proxy_c.shift(1))
    r_o = np.where(use_primary, primary_o / primary_c.shift(1), proxy_o / proxy_c.shift(1))
    r_c = pd.Series(r_c, index=primary_c.index).fillna(1.0)
    r_o = pd.Series(r_o, index=primary_c.index).fillna(1.0)
    c = r_c.cumprod() * 100.0
    o = c.shift(1) * r_o
    o.iloc[0] = c.iloc[0]
    return c, o


def instruments(m: Market, mode: str):
    """Return dict ticker -> (adj_close, adj_open, signal_close) for the run."""
    if mode == "real":
        return {t: (m.adj_close[t], m.adj_open[t], m.sig_close[t]) for t in ["QQQ", "TQQQ", "SQQQ", "SPMO"]}
    tq_c, tq_o = synth_leveraged(m, 3.0, CFG.tqqq_er, 2.0, 0.0)
    sq_c, sq_o = synth_leveraged(m, -3.0, CFG.sqqq_er, 0.0, 1.0)
    sp_c, sp_o = splice(m.adj_close["SPMO"], m.adj_open["SPMO"], m.adj_close["SPY"], m.adj_open["SPY"])
    return {"QQQ": (m.adj_close["QQQ"], m.adj_open["QQQ"], m.sig_close["QQQ"]),
            "TQQQ": (tq_c, tq_o, tq_c), "SQQQ": (sq_c, sq_o, sq_c), "SPMO": (sp_c, sp_o, sp_c)}


# =============================================================================
# SIGNALS + STATE MACHINE
# =============================================================================
def conditions(m: Market, cfg: Config) -> pd.DataFrame:
    q = m.qqq_close
    d = pd.DataFrame(index=m.idx)
    d["qqq"] = q
    d["sma50"] = q.rolling(cfg.sma_fast).mean()
    d["sma200"] = q.rolling(cfg.sma_slow).mean()
    d["sma200_prev"] = d["sma200"].shift(cfg.slope_lookback)
    d["high252"] = q.rolling(cfg.high_lookback, min_periods=1).max()
    d["dd"] = q / d["high252"] - 1
    d["vix"] = m.vix
    d["vix_avg"] = m.vix.rolling(cfg.vix_avg_len).mean()
    d["vix3m"] = m.vix3m
    d["ratio"] = m.vix / m.vix3m
    d["qqq_ema10"] = q.ewm(span=cfg.qqq_ema_len, adjust=False).mean()
    has_ts = d["ratio"].notna()
    rising = d["sma200"] > d["sma200_prev"]
    falling = d["sma200"] < d["sma200_prev"]
    d["c_riskon"] = ((q > d["sma200"]) & (d["sma50"] > d["sma200"]) & rising & (d["vix"] < cfg.riskon_vix_cap)
                     & (~has_ts | (d["ratio"] < cfg.term_ratio_cap)))
    d["c_crash"] = ((q < d["sma200"]) & falling & (d["dd"] <= -cfg.crash_dd) & (d["vix"] > cfg.crash_vix)
                    & (~has_ts | (d["ratio"] > cfg.term_ratio_cap)))
    d["c_corr_ma"] = q < d["sma50"]
    d["c_corr_dd"] = d["dd"] <= -cfg.correction_dd
    d["c_correction"] = (d["c_corr_ma"] | d["c_corr_dd"]) & ~d["c_crash"]
    # Recovery (see assumptions): "not yet risk-on" is enforced by the state machine, not here,
    # otherwise a V-shaped rebound that satisfies risk-on would strand the strategy in cash.
    d["c_recovery"] = (q > d["sma50"]) & (d["vix"] < d["vix_avg"])
    d["valid"] = d["sma200_prev"].notna() & d["vix_avg"].notna()
    return d


def streak(b: pd.Series) -> np.ndarray:
    a = b.fillna(False).to_numpy(bool)
    out = np.zeros(len(a), int)
    run = 0
    for i, v in enumerate(a):
        run = run + 1 if v else 0
        out[i] = run
    return out


ALLOWED = {
    "Risk-on": ["Crash", "Correction"],
    "Correction": ["Crash", "Recovery"],
    "Crash": ["Recovery"],
    "Recovery": ["Crash", "Correction", "Risk-on"],
}
DEFENSIVE = {"Crash", "Correction"}


def run_regimes(d: pd.DataFrame, sqqq_sig: pd.Series, cfg: Config, variant: str) -> pd.DataFrame:
    """Walk the state machine close by close. Returns regime + SQQQ sleeve flag per day
    (decided at that day's close, traded next open)."""
    n = len(d)
    st = {
        "Risk-on": streak(d["c_riskon"]), "Crash": streak(d["c_crash"]),
        "Correction": streak(d["c_correction"]), "Recovery": streak(d["c_recovery"]),
    }
    # Recovery -> Correction uses only the 50D leg (fresh breakdown). See assumptions.
    st["Correction_from_recovery"] = streak(d["c_corr_ma"] & ~d["c_crash"])
    sqqq_sma = sqqq_sig.rolling(cfg.sqqq_sma_len).mean().to_numpy()
    sq = sqqq_sig.to_numpy()
    q = d["qqq"].to_numpy(); ema = d["qqq_ema10"].to_numpy(); vix = d["vix"].to_numpy()
    valid = d["valid"].to_numpy()

    regime = np.array([None] * n, dtype=object)
    sleeve = np.zeros(n, bool)
    exit_reason = np.array([""] * n, dtype=object)
    cur, days_in = None, 0
    s_on, s_used, s_held, vix_peak = False, False, 0, np.nan
    for i in range(n):
        if not valid[i]:
            continue
        if cur is None:  # initial state (see assumptions)
            if d["c_riskon"].iat[i]: cur = "Risk-on"
            elif d["c_crash"].iat[i]: cur = "Crash"
            elif d["c_correction"].iat[i]: cur = "Correction"
            else: cur = "Recovery"
            days_in = 0
        else:
            days_in += 1
            new = None
            for cand in ALLOWED[cur]:   # ordered most defensive first
                key = "Correction_from_recovery" if (cur == "Recovery" and cand == "Correction") else cand
                if st[key][i] < cfg.confirm_days:
                    continue
                if cand not in DEFENSIVE and days_in < cfg.min_hold_days:
                    continue
                new = cand
                break
            if new is not None:
                cur, days_in = new, 0
                if new == "Crash":
                    s_used = False
                    vix_peak = vix[i]
                    s_on, s_held = True, 0
                    s_used = True
                elif s_on:  # leaving Crash closes the sleeve via the rebalance
                    s_on = False
                    exit_reason[i] = "regime change"
        # SQQQ sleeve exit checks (only while it is held, from the first close after the fill)
        if cur == "Crash":
            vix_peak = np.nanmax([vix_peak, vix[i]])
            if s_on and days_in > 0:
                s_held += 1
                reason = ""
                if variant == "A" and sq[i] < sqqq_sma[i]:
                    reason = "SQQQ < 10D SMA"
                elif variant == "B" and q[i] > ema[i]:
                    reason = "QQQ > 10D EMA"
                elif vix[i] <= vix_peak * (1 - cfg.sqqq_vix_retrace):
                    reason = "VIX -20% from peak"
                elif s_held >= cfg.sqqq_max_hold:
                    reason = "max hold"
                if reason:
                    s_on = False
                    exit_reason[i] = reason
            elif not s_on and cfg.sqqq_allow_reentry and s_used and days_in > 0:
                # optional re-entry: crash conditions re-confirmed and sleeve exit trigger no longer true
                if st["Crash"][i] >= cfg.confirm_days and (sq[i] > sqqq_sma[i] if variant == "A" else q[i] < ema[i]):
                    s_on, s_held = True, 0
        regime[i] = cur
        sleeve[i] = s_on and cur == "Crash"
    out = pd.DataFrame({"regime": regime, "sqqq_on": sleeve, "sqqq_exit_reason": exit_reason}, index=d.index)
    return out


def target_weights(reg: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=reg.index, columns=["SPMO", "TQQQ", "SQQQ", "CASH"])
    r = reg["regime"]
    w.loc[r == "Risk-on", ["SPMO", "TQQQ"]] = 0.5
    w.loc[r == "Recovery", "SPMO"] = 1.0
    w.loc[r == "Correction", "CASH"] = 1.0
    crash = r == "Crash"
    w.loc[crash & reg["sqqq_on"], "SQQQ"] = cfg.sqqq_weight
    w.loc[crash, "CASH"] = 1.0 - w.loc[crash, "SQQQ"]
    w.loc[r.isna(), "CASH"] = 1.0
    return w


# =============================================================================
# PORTFOLIO ENGINE
# =============================================================================
def simulate(inst: dict, rf_annual: pd.Series, targets: pd.DataFrame, start: str, cfg: Config,
             force_rebal: pd.Series | None = None, drift_band: float | None = None, label: str = "",
             trade_on_change: bool = True):
    """targets: weights decided at each close (cols = tickers + CASH). Trades at next open."""
    drift_band = cfg.drift_band if drift_band is None else drift_band
    idx = targets.index[targets.index >= pd.Timestamp(start)]
    tick = [c for c in targets.columns if c != "CASH"]
    C = {t: inst[t][0].reindex(idx).to_numpy() for t in tick}
    O = {t: inst[t][1].reindex(idx).to_numpy() for t in tick}
    T = targets.reindex(idx).to_numpy()
    # target decided at the close BEFORE the first day
    prev_target = targets.loc[:idx[0]].iloc[-2].to_numpy() if len(targets.loc[:idx[0]]) > 1 else T[0]
    force = (force_rebal.reindex(idx).fillna(False).to_numpy() if force_rebal is not None
             else np.zeros(len(idx), bool))
    rf = (rf_annual.shift(1).reindex(idx).fillna(0.0).to_numpy() / 252) if cfg.use_tbill else np.zeros(len(idx))
    slip = cfg.slippage_bps / 1e4
    k = len(tick)
    hold = np.zeros(k); cash = 1.0
    pending = prev_target.copy(); pending_reason = "initial"
    eq = np.zeros(len(idx)); wts = np.zeros((len(idx), k + 1)); turn = np.zeros(len(idx))
    trades = []
    cur_target = prev_target.copy()
    for i in range(len(idx)):
        # overnight: previous close -> today's open
        if i > 0:
            for j, t in enumerate(tick):
                if hold[j]:
                    hold[j] *= O[t][i] / C[t][i - 1]
        if pending is not None:
            V = hold.sum() + cash
            new = pending[:k] * V
            traded = np.abs(new - hold).sum()
            cost = traded * slip
            V2 = V - cost
            new = pending[:k] * V2
            for j, t in enumerate(tick):
                dv = new[j] - hold[j]
                if abs(dv) > 1e-9 * V:
                    trades.append({"date": idx[i].date(), "run": label, "ticker": t,
                                   "side": "BUY" if dv > 0 else "SELL", "notional_pct_of_equity": round(100 * dv / V, 3),
                                   "fill_price_adj_open": round(O[t][i], 4), "reason": pending_reason})
            hold = new; cash = pending[k] * V2
            turn[i] = traded / V / 2   # one-way
            pending = None
        # open -> close, cash accrues one day of interest
        for j, t in enumerate(tick):
            if hold[j]:
                hold[j] *= C[t][i] / O[t][i]
        cash *= 1 + rf[i]
        V = hold.sum() + cash
        eq[i] = V
        w_now = np.append(hold, cash) / V
        wts[i] = w_now
        tgt = T[i]
        if trade_on_change and not np.allclose(tgt, cur_target):
            pending, pending_reason = tgt.copy(), "regime/sleeve change"
        elif force[i]:
            pending, pending_reason = tgt.copy(), "scheduled"
        elif np.max(np.abs(w_now - tgt)) > drift_band:
            pending, pending_reason = tgt.copy(), "drift > band"
        cur_target = tgt.copy()
    res = pd.DataFrame(wts, index=idx, columns=tick + ["CASH"])
    res["equity"] = eq
    res["turnover"] = turn
    return res, pd.DataFrame(trades)


# =============================================================================
# METRICS
# =============================================================================
def metrics(eq: pd.Series, rf_annual: pd.Series, cfg: Config) -> dict:
    eq = eq.dropna()
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    dd = eq / eq.cummax() - 1
    rf = (rf_annual.shift(1).reindex(r.index).fillna(0) / 252) if cfg.use_tbill else 0 * r
    ex = r - rf
    vol = r.std() * np.sqrt(252)
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252)
    yearly = eq.resample("YE").last().pct_change()
    yearly.iloc[0] = eq.resample("YE").last().iloc[0] / eq.iloc[0] - 1
    monthly = eq.resample("ME").last().pct_change()
    monthly.iloc[0] = eq.resample("ME").last().iloc[0] / eq.iloc[0] - 1
    return {
        "CAGR": cagr, "Max DD": dd.min(), "Vol": vol,
        "Sharpe": ex.mean() * 252 / vol if vol else np.nan,
        "Sortino": ex.mean() * 252 / downside if downside else np.nan,
        "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "Worst year": yearly.min(), "Worst year label": str(yearly.idxmin().year),
        "Worst month": monthly.min(), "Worst month label": monthly.idxmin().strftime("%Y-%m"),
        "Total return": eq.iloc[-1] / eq.iloc[0] - 1, "Years": yrs,
    }


def window_stats(eq: pd.Series, a: str, b: str):
    s = eq.loc[:b]
    pre = s.loc[:pd.Timestamp(a) - pd.Timedelta(days=1)]
    if pre.empty or s.loc[a:].empty:
        return np.nan, np.nan
    w = pd.concat([pre.iloc[-1:], s.loc[a:]])
    return w.iloc[-1] / w.iloc[0] - 1, (w / w.cummax() - 1).min()


def sleeve_trades(res: pd.DataFrame, reg: pd.DataFrame, inst: dict, label: str) -> pd.DataFrame:
    """Round trips of the SQQQ sleeve, priced at adjusted open fills."""
    on = reg["sqqq_on"].reindex(res.index).fillna(False).to_numpy()
    idx = res.index
    O = inst["SQQQ"][1].reindex(idx).to_numpy()
    rows = []
    i = 0
    while i < len(idx) - 1:
        if on[i] and (i == 0 or not on[i - 1]):
            e = i + 1  # fill next open
            j = i
            while j + 1 < len(idx) and on[j + 1]:
                j += 1
            x = j + 1  # signal off at close j+1 -> exit at open j+2
            x_fill = min(x + 1, len(idx) - 1)
            open_trade = x >= len(idx) - 1 and on[-1]
            ret = O[x_fill] / O[e] - 1 if not open_trade else inst["SQQQ"][0].reindex(idx).iloc[-1] / O[e] - 1
            reason = reg["sqqq_exit_reason"].reindex(idx).iat[min(x, len(idx) - 1)] if not open_trade else "still open"
            rows.append({"run": label, "entry_signal": idx[i].date(), "entry_fill": idx[e].date(),
                         "exit_fill": idx[x_fill].date() if not open_trade else None,
                         "hold_days": x_fill - e, "return": ret, "exit_reason": reason or "regime change"})
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows)


def sleeve_scorecard(st: pd.DataFrame) -> dict:
    if st.empty:
        return {"Trades": 0, "Win rate": np.nan, "Avg trade": np.nan, "Worst trade": np.nan,
                "Best trade": np.nan, "Avg hold (days)": np.nan}
    return {"Trades": len(st), "Win rate": (st["return"] > 0).mean(), "Avg trade": st["return"].mean(),
            "Worst trade": st["return"].min(), "Best trade": st["return"].max(),
            "Avg hold (days)": st["hold_days"].mean()}


def tax_stats(res: pd.DataFrame, inst: dict) -> dict:
    """Rough taxable-account diagnostics: holding episodes per instrument (in -> fully out),
    share closed inside a year, and loss exits re-bought within 30 days (wash-sale risk)."""
    out = {"episodes": 0, "short_term": 0, "loss_exits": 0, "wash_risk": 0}
    for t in ["SPMO", "TQQQ", "SQQQ"]:
        held = res[t] > 1e-6
        starts = res.index[held & ~held.shift(1, fill_value=False)]
        ends = res.index[~held & held.shift(1, fill_value=False)]
        px = inst[t][0].reindex(res.index)
        for s in starts:
            e = ends[ends > s]
            if len(e) == 0:
                continue
            e = e[0]
            out["episodes"] += 1
            if (e - s).days < 365:
                out["short_term"] += 1
            if px.loc[e] < px.loc[s]:
                out["loss_exits"] += 1
                nxt = starts[starts > e]
                if len(nxt) and (nxt[0] - e).days <= 30:
                    out["wash_risk"] += 1
    return out


# =============================================================================
# RUNS
# =============================================================================
def run_strategy(m, inst, cfg, variant, start, label):
    d = conditions(m, cfg)
    reg = run_regimes(d, inst["SQQQ"][2], cfg, variant)
    tw = target_weights(reg, cfg)
    res, trades = simulate(inst, m.rf_annual, tw, start, cfg, label=label)
    return d, reg, res, trades


def run_benchmarks(m, inst, cfg, start):
    out = {}
    idx = m.idx
    for t in ["QQQ", "TQQQ", "SPMO"]:
        w = pd.DataFrame(0.0, index=idx, columns=["QQQ", "TQQQ", "SPMO", "CASH"]); w[t] = 1.0
        res, _ = simulate(inst, m.rf_annual, w, start, cfg, drift_band=9.9)
        out[f"B&H {t}"] = res["equity"]
    w = pd.DataFrame(0.0, index=idx, columns=["TQQQ", "SPMO", "CASH"]); w[["TQQQ", "SPMO"]] = 0.5
    month_end = pd.Series(idx.month != np.roll(idx.month, -1), index=idx)
    res, _ = simulate(inst, m.rf_annual, w, start, cfg, force_rebal=month_end, drift_band=9.9)
    out["50/50 SPMO/TQQQ monthly"] = res["equity"]
    return out


def sensitivity(m, inst, start, variant="A"):
    rows = []
    base = CFG
    # one-at-a-time
    for p, vals in SENSITIVITY.items():
        for v in vals:
            cfg = replace(base, **{p: v})
            _, _, res, _ = run_strategy(m, inst, cfg, variant, start, "")
            mt = metrics(res["equity"], m.rf_annual, cfg)
            rows.append({"param": p, "value": v, "base": v == getattr(base, p),
                         "CAGR": mt["CAGR"], "Max DD": mt["Max DD"], "Sharpe": mt["Sharpe"]})
    oat = pd.DataFrame(rows)
    # full grid (81 combos) for a stability distribution
    grid = []
    for combo in itertools.product(*SENSITIVITY.values()):
        cfg = replace(base, **dict(zip(SENSITIVITY.keys(), combo)))
        _, _, res, _ = run_strategy(m, inst, cfg, variant, start, "")
        mt = metrics(res["equity"], m.rf_annual, cfg)
        grid.append({**dict(zip(SENSITIVITY.keys(), combo)), "CAGR": mt["CAGR"], "Max DD": mt["Max DD"]})
    return oat, pd.DataFrame(grid)


def validate_synthetics(m: Market) -> pd.DataFrame:
    syn = instruments(m, "ext")
    rows = []
    for t in ["TQQQ", "SQQQ"]:
        real = m.adj_close[t].loc["2010-03-01":].dropna()
        s = syn[t][0].reindex(real.index)
        rr, rs = real.pct_change().dropna(), s.pct_change().dropna()
        diff = (rs - rr).dropna()
        yrs = (real.index[-1] - real.index[0]).days / 365.25
        rows.append({"Ticker": t, "From": str(real.index[0].date()), "Tracking error (ann.)": diff.std() * np.sqrt(252),
                     "Mean daily diff (bps)": diff.mean() * 1e4, "Correlation": rr.corr(rs),
                     "Real total return": real.iloc[-1] / real.iloc[0] - 1,
                     "Synthetic total return": s.iloc[-1] / s.iloc[0] - 1,
                     "Real CAGR": (real.iloc[-1] / real.iloc[0]) ** (1 / yrs) - 1,
                     "Synthetic CAGR": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1})
    return pd.DataFrame(rows)


def robinhood_check(m: Market) -> pd.DataFrame:
    if not os.path.exists(RH_SPOTCHECK):
        return pd.DataFrame()
    rh = json.load(open(RH_SPOTCHECK))
    rows = []
    for date, vals in rh["equities"].items():
        for t, v in vals.items():
            y = m.sig_close[t].get(pd.Timestamp(date), np.nan)
            rows.append({"Ticker": t, "Date": date, "Robinhood": v, "Yahoo": y, "Diff %": (y / v - 1) * 100})
    for date, v in rh.get("VIX", {}).items():
        if v is None:
            continue
        y = m.vix.get(pd.Timestamp(date), np.nan)
        rows.append({"Ticker": "VIX", "Date": date, "Robinhood": v, "Yahoo": y, "Diff %": (y / v - 1) * 100})
    return pd.DataFrame(rows)


# =============================================================================
# CHARTS
# =============================================================================
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
SERIES_COLORS = {"Strategy A (SQQQ<10D SMA exit)": "#1f4e9c", "Strategy B (QQQ>10D EMA exit)": "#7b4fb0",
                 "B&H QQQ": "#888888", "B&H TQQQ": "#e07b39", "B&H SPMO": "#3a9e8f",
                 "50/50 SPMO/TQQQ monthly": "#c9a227"}


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_equity(curves: dict, title: str) -> str:
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, s in curves.items():
        s = s / s.iloc[0]
        lw = 2.0 if k.startswith("Strategy") else 1.1
        ax.plot(s.index, s, label=f"{k}  ({s.iloc[-1]:,.1f}x)", lw=lw, color=SERIES_COLORS.get(k))
        ax2.plot(s.index, (s / s.cummax() - 1) * 100, lw=lw * 0.8, color=SERIES_COLORS.get(k))
    ax.set_yscale("log"); ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel("Growth of $1 (log)"); ax.legend(loc="upper left", fontsize=8)
    ax2.set_ylabel("Drawdown %"); ax2.set_title("Underwater", loc="left", fontsize=9)
    fig.tight_layout()
    return fig_to_b64(fig)


def shade_regimes(ax, reg: pd.Series):
    r = reg.dropna()
    blocks = (r != r.shift()).cumsum()
    for _, g in r.groupby(blocks):
        ax.axvspan(g.index[0], g.index[-1] + pd.Timedelta(days=1), color=REGIME_COLORS[g.iloc[0]], alpha=0.28, lw=0)


def chart_regimes(d: pd.DataFrame, reg: pd.Series, title: str, states=None, xlabel="QQQ") -> str:
    states = states or REGIMES
    fig, ax = plt.subplots(figsize=(11, 4.2))
    shade_regimes(ax, reg)
    ax.plot(d.index, d["qqq"], color="black", lw=0.9, label=xlabel)
    ax.plot(d.index, d["sma200"], color="#444", lw=0.8, ls="--", label="200D SMA")
    ax.set_yscale("log"); ax.set_title(title, loc="left", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=REGIME_COLORS[k], alpha=0.5) for k in states]
    l1 = ax.legend(handles, states, loc="upper left", ncol=4, fontsize=8)
    ax.add_artist(l1); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_sqqq(d: pd.DataFrame, reg: pd.Series, trades: dict, title: str) -> str:
    episodes = []
    for st in trades.values():
        for _, r in st.iterrows():
            episodes.append(pd.Timestamp(r["entry_fill"]))
    n = len(trades)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.3 * n), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (name, st) in zip(axes, trades.items()):
        shade_regimes(ax, reg)
        ax.plot(d.index, d["qqq"], color="black", lw=0.8)
        ax.set_yscale("log")
        for _, r in st.iterrows():
            e = pd.Timestamp(r["entry_fill"]); x = pd.Timestamp(r["exit_fill"]) if pd.notna(r["exit_fill"]) else d.index[-1]
            c = "#2e9e5b" if r["return"] > 0 else "#d9534f"
            ax.axvspan(e, x, color=c, alpha=0.55, lw=0)
            ax.scatter([e], [d["qqq"].asof(e)], marker="v", color="#d9534f", s=28, zorder=5)
            ax.scatter([x], [d["qqq"].asof(x)], marker="^", color="#1f4e9c", s=28, zorder=5)
        wins = (st["return"] > 0).sum() if len(st) else 0
        ax.set_title(f"{name}: {len(st)} SQQQ trades, {wins} winners  (▼ entry, ▲ exit; dark green/red band = winning/losing hold)",
                     loc="left", fontsize=9, fontweight="bold")
    axes[0].text(0, 1.18, title, transform=axes[0].transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_sleeve_returns(trades: dict) -> str:
    fig, axes = plt.subplots(1, len(trades), figsize=(11, 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, st) in zip(axes, trades.items()):
        if st.empty:
            continue
        lbl = [str(x)[:7] for x in st["entry_fill"]]
        ax.bar(range(len(st)), st["return"] * 100, color=["#2e9e5b" if r > 0 else "#d9534f" for r in st["return"]])
        ax.set_xticks(range(len(st))); ax.set_xticklabels(lbl, rotation=70, fontsize=7)
        ax.set_xlim(-0.8, max(len(st), 8) - 0.2)
        ax.axhline(0, color="black", lw=0.6); ax.set_title(name, loc="left", fontsize=9, fontweight="bold")
    axes[0].set_ylabel("SQQQ trade return %")
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_sensitivity(grid_real: pd.DataFrame, grid_ext: pd.DataFrame, base_real, base_ext) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, g, b, ttl in [(axes[0], grid_real, base_real, "Real ETFs 2015-"), (axes[1], grid_ext, base_ext, "Extended 2000- (synthetic)")]:
        sc = ax.scatter(g["Max DD"] * 100, g["CAGR"] * 100, c=g["confirm_days"], cmap="viridis", s=26, alpha=0.85)
        ax.scatter([b["Max DD"] * 100], [b["CAGR"] * 100], marker="*", s=220, color="#d9534f", label="spec defaults", zorder=5)
        ax.set_xlabel("Max drawdown %"); ax.set_ylabel("CAGR %"); ax.set_title(f"{ttl}: all 81 combos", loc="left", fontweight="bold")
        ax.legend(loc="lower right")
        fig.colorbar(sc, ax=ax, label="confirm days")
    fig.tight_layout()
    return fig_to_b64(fig)


def chart_synth(m: Market) -> str:
    syn = instruments(m, "ext")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, t in zip(axes, ["TQQQ", "SQQQ"]):
        real = m.adj_close[t].loc["2010-03-01":].dropna()
        s = syn[t][0].reindex(real.index)
        ax.plot(real.index, real / real.iloc[0], label=f"real {t}", color="black", lw=1)
        ax.plot(s.index, s / s.iloc[0], label=f"synthetic {t}", color="#e07b39", lw=1, ls="--")
        ax.set_yscale("log"); ax.legend(); ax.set_title(f"{t}: real vs synthetic (log)", loc="left", fontweight="bold")
    fig.tight_layout()
    return fig_to_b64(fig)


# =============================================================================
# REPORT
# =============================================================================
def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{nd}f}%"


def num(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def html_table(df: pd.DataFrame, fmt: dict | None = None, cls="") -> str:
    fmt = fmt or {}
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            s = f(v) if f else (v if isinstance(v, str) else (num(v) if isinstance(v, (float, np.floating)) else str(v)))
            neg = isinstance(v, (float, np.floating)) and not np.isnan(v) and v < 0 and f in (pct,)
            cells.append(f"<td class='{'neg' if neg else ''}'>{s}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def metrics_table(curves: dict, regs: dict, m: Market, cfg: Config, extra: dict) -> pd.DataFrame:
    rows = []
    for k, s in curves.items():
        mt = metrics(s, m.rf_annual, cfg)
        row = {"Series": k, "CAGR": mt["CAGR"], "Max DD": mt["Max DD"], "Vol": mt["Vol"], "Sharpe": mt["Sharpe"],
               "Sortino": mt["Sortino"], "Calmar": mt["Calmar"],
               "Worst year": f"{pct(mt['Worst year'])} ({mt['Worst year label']})",
               "Worst month": f"{pct(mt['Worst month'])} ({mt['Worst month label']})"}
        row.update(extra.get(k, {}))
        rows.append(row)
    return pd.DataFrame(rows)


def current_state(d: pd.DataFrame, reg: pd.DataFrame, cfg: Config) -> tuple[str, pd.DataFrame]:
    last = d.index[-1]
    r = d.loc[last]
    cur = reg["regime"].iloc[-1]
    blocks = (reg["regime"] != reg["regime"].shift()).cumsum()
    days_in = int((blocks == blocks.iloc[-1]).sum()) - 1
    since = reg.index[blocks == blocks.iloc[-1]][0].date()
    def st(col):
        return int(streak(d[col])[-1])
    rows = [
        ("Risk-on", "QQQ > 200D SMA", f"{r.qqq:.2f} vs {r.sma200:.2f}", f"{(r.qqq / r.sma200 - 1) * 100:+.1f}%", r.qqq > r.sma200),
        ("Risk-on", "50D > 200D", f"{r.sma50:.2f} vs {r.sma200:.2f}", f"{(r.sma50 / r.sma200 - 1) * 100:+.1f}%", r.sma50 > r.sma200),
        ("Risk-on", "200D rising (vs 20d ago)", f"{r.sma200:.2f} vs {r.sma200_prev:.2f}", f"{(r.sma200 / r.sma200_prev - 1) * 100:+.2f}%", r.sma200 > r.sma200_prev),
        ("Risk-on", f"VIX < {cfg.riskon_vix_cap:g}", f"{r.vix:.2f}", f"{cfg.riskon_vix_cap - r.vix:+.2f} pts headroom", r.vix < cfg.riskon_vix_cap),
        ("Risk-on", "VIX/VIX3M < 1.0", f"{r.ratio:.3f}", f"{1 - r.ratio:+.3f} headroom", r.ratio < 1),
        ("Correction", "QQQ < 50D SMA", f"{r.qqq:.2f} vs {r.sma50:.2f}", f"{(r.qqq / r.sma50 - 1) * 100:+.1f}%", r.qqq < r.sma50),
        ("Correction", f"QQQ ≥ {cfg.correction_dd:.0%} below 252D high", f"{r.dd * 100:.1f}% from {r.high252:.2f}", f"{(r.dd + cfg.correction_dd) * 100:+.1f} pts to trigger", r.dd <= -cfg.correction_dd),
        ("Crash", "QQQ < 200D", f"{r.qqq:.2f} vs {r.sma200:.2f}", f"{(r.qqq / r.sma200 - 1) * 100:+.1f}%", r.qqq < r.sma200),
        ("Crash", "200D falling", f"{r.sma200:.2f} vs {r.sma200_prev:.2f}", "", r.sma200 < r.sma200_prev),
        ("Crash", f"QQQ ≥ {cfg.crash_dd:.0%} below high", f"{r.dd * 100:.1f}%", f"{(r.dd + cfg.crash_dd) * 100:+.1f} pts to trigger", r.dd <= -cfg.crash_dd),
        ("Crash", f"VIX > {cfg.crash_vix:g}", f"{r.vix:.2f}", f"{cfg.crash_vix - r.vix:+.2f} pts to trigger", r.vix > cfg.crash_vix),
        ("Crash", "VIX/VIX3M > 1.0", f"{r.ratio:.3f}", f"{1 - r.ratio:+.3f} to trigger", r.ratio > 1),
        ("Recovery", "QQQ > 50D SMA", f"{r.qqq:.2f} vs {r.sma50:.2f}", f"{(r.qqq / r.sma50 - 1) * 100:+.1f}%", r.qqq > r.sma50),
        ("Recovery", "VIX < its 10D avg", f"{r.vix:.2f} vs {r.vix_avg:.2f}", f"{r.vix_avg - r.vix:+.2f} pts", r.vix < r.vix_avg),
    ]
    df = pd.DataFrame(rows, columns=["Regime", "Condition", "Value", "Distance", "Met"])
    df["Met"] = df["Met"].map(lambda b: "✅" if bool(b) else "❌")
    streaks = (f"Consecutive closes with conditions met: Risk-on {st('c_riskon')}, Correction {st('c_correction')}, "
               f"Crash {st('c_crash')}, Recovery {st('c_recovery')} (need {cfg.confirm_days}).")
    head = (f"<p class='big'>As of the {last.date()} close the regime is <b style='color:{REGIME_COLORS[cur]}'>{cur}</b> "
            f"(since {since}, {days_in} trading days). {streaks}</p>")
    return head, df


CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1180px;margin:24px auto;padding:0 18px;color:#1d2430;line-height:1.45}
h1{margin-bottom:2px} h2{border-bottom:2px solid #e4e7ec;padding-bottom:4px;margin-top:34px} h3{margin-bottom:6px}
.sub{color:#5a6575;margin-top:0} img{max-width:100%;border:1px solid #eef0f3;border-radius:6px;margin:6px 0 14px}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0 16px;width:auto;display:block;overflow-x:auto} th,td{padding:4px 9px;border-bottom:1px solid #e9ecef;text-align:right}
th{background:#f5f7fa;text-align:right} td:first-child,th:first-child{text-align:left} td.neg{color:#b02a2a}
.verdict{background:#f6f8fb;border-left:4px solid #1f4e9c;padding:10px 18px;border-radius:4px}
.warn{background:#fff7e6;border-left:4px solid #f2b134;padding:8px 16px;border-radius:4px}
.big{font-size:15px} .grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px} code{background:#f2f4f7;padding:1px 4px;border-radius:3px}
.small{font-size:12px;color:#5a6575}
"""


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    raw = drop_incomplete_today(load_raw(args.refresh))
    m, data_notes = build_market(raw)
    cfg = CFG
    inst_real, inst_ext = instruments(m, "real"), instruments(m, "ext")
    cfg0 = replace(cfg, use_tbill=False)

    runs = {}
    for period, inst, start in [("real", inst_real, REAL_START), ("ext", inst_ext, EXT_START)]:
        for v in ["A", "B"]:
            for c, tag in [(cfg, "tbill"), (cfg0, "0cash")]:
                label = f"{period}-{v}-{tag}"
                runs[label] = run_strategy(m, inst, c, v, start, label)
        runs[f"{period}-bench"] = run_benchmarks(m, inst, cfg, start)
        runs[f"{period}-bench0"] = run_benchmarks(m, inst, cfg0, start)

    name = {"A": "Strategy A (SQQQ<10D SMA exit)", "B": "Strategy B (QQQ>10D EMA exit)"}
    sections = {}
    all_sleeves = []
    for period, inst, start, ttl in [("real", inst_real, REAL_START, "Real ETFs, Oct 2015 → latest close"),
                                     ("ext", inst_ext, EXT_START, "Extended, Jan 2000 → latest close (synthetic TQQQ/SQQQ, SPY proxy for SPMO pre-2015)")]:
        curves = {name[v]: runs[f"{period}-{v}-tbill"][2]["equity"] for v in "AB"}
        curves.update(runs[f"{period}-bench"])
        curves0 = {name[v]: runs[f"{period}-{v}-0cash"][2]["equity"] for v in "AB"}
        curves0.update(runs[f"{period}-bench0"])
        d, reg, _, _ = runs[f"{period}-A-tbill"]
        dwin = d.loc[start:]; regwin = reg.loc[start:]
        extra = {}
        sleeves = {}
        for v in "AB":
            _, rg, res, tr = runs[f"{period}-{v}-tbill"]
            rgw = rg.loc[start:]
            yrs = (res.index[-1] - res.index[0]).days / 365.25
            switches = (rgw["regime"] != rgw["regime"].shift()).sum() - 1
            ts = tax_stats(res, inst)
            n_events = tr["date"].nunique() if not tr.empty else 0
            extra[name[v]] = {"Turnover/yr (1-way)": f"{res['turnover'].sum() / yrs * 100:.0f}%",
                              "Rebalance days/yr": f"{n_events / yrs:.1f}", "Regime switches/yr": f"{switches / yrs:.1f}"}
            st = sleeve_trades(res, rg, inst, f"{period}-{v}")
            sleeves[name[v]] = st
            all_sleeves.append(st)
            extra[name[v]]["_tax"] = ts
        mt = metrics_table(curves, None, m, cfg, {k: {kk: vv for kk, vv in e.items() if kk != "_tax"} for k, e in extra.items()})
        mt0 = metrics_table(curves0, None, m, cfg0, {})
        fmt = {c: pct for c in ["CAGR", "Max DD", "Vol"]}
        # regime time share
        share = regwin["regime"].value_counts(normalize=True).reindex(REGIMES).fillna(0)
        # crisis table
        crows = []
        for cname, a, b in CRISES:
            if pd.Timestamp(a) < pd.Timestamp(start) or pd.Timestamp(a) > m.idx[-1]:
                continue
            row = {"Window": f"{cname}<br><span class='small'>{a} → {b}</span>"}
            for k, s in curves.items():
                ret, mdd = window_stats(s, a, b)
                row[k] = f"{pct(ret)}<br><span class='small'>DD {pct(mdd)}</span>"
            crows.append(row)
        crisis_df = pd.DataFrame(crows)
        score = pd.DataFrame([{"Variant": k, **sleeve_scorecard(v)} for k, v in sleeves.items()])
        tax = pd.DataFrame([{"Variant": k, "Position episodes": e["_tax"]["episodes"],
                             "Closed < 1 year (short-term)": e["_tax"]["short_term"],
                             "Exits at a loss": e["_tax"]["loss_exits"],
                             "…re-bought ≤30 days (wash-sale risk)": e["_tax"]["wash_risk"]} for k, e in extra.items()])
        sections[period] = dict(
            title=ttl, start=start,
            eq_img=chart_equity(curves, f"Equity, {ttl}"),
            reg_img=chart_regimes(dwin, regwin["regime"], f"QQQ shaded by regime, {ttl}"),
            sqqq_img=chart_sqqq(dwin, regwin["regime"], sleeves, f"SQQQ sleeve trades on QQQ, {ttl}"),
            sleeve_bar=chart_sleeve_returns(sleeves),
            metrics=html_table(mt, fmt), metrics0=html_table(mt0[["Series", "CAGR", "Max DD", "Sharpe", "Calmar"]], fmt),
            share=" · ".join(f"<b style='color:{REGIME_COLORS[k]}'>{k}</b> {v * 100:.0f}%" for k, v in share.items()),
            crisis=html_table(crisis_df), score=html_table(score, {"Win rate": pct, "Avg trade": pct, "Worst trade": pct, "Best trade": pct, "Avg hold (days)": lambda x: num(x, 1)}),
            sleeves=sleeves, tax=html_table(tax), curves=curves,
        )

    # outputs: CSVs
    def daily_csv(period, start, path):
        d, rA, resA, _ = runs[f"{period}-A-tbill"]
        _, rB, resB, _ = runs[f"{period}-B-tbill"]
        out = d.loc[start:, ["qqq", "sma50", "sma200", "sma200_prev", "high252", "dd", "vix", "vix_avg", "vix3m", "ratio",
                             "c_riskon", "c_correction", "c_crash", "c_recovery"]].copy()
        out["regime"] = rA["regime"].loc[start:]
        out["sqqq_on_A"] = rA["sqqq_on"].loc[start:]; out["sqqq_on_B"] = rB["sqqq_on"].loc[start:]
        out["sqqq_exit_reason_A"] = rA["sqqq_exit_reason"].loc[start:]; out["sqqq_exit_reason_B"] = rB["sqqq_exit_reason"].loc[start:]
        for tag, res in [("A", resA), ("B", resB)]:
            for c in ["SPMO", "TQQQ", "SQQQ", "CASH"]:
                out[f"w_{c}_{tag}"] = res[c].round(4)
            out[f"equity_{tag}"] = res["equity"].round(6)
        out.round(4).to_csv(path, index_label="date")
    daily_csv("real", REAL_START, os.path.join(OUT_DIR, "daily_regimes.csv"))
    daily_csv("ext", EXT_START, os.path.join(OUT_DIR, "daily_regimes_extended.csv"))
    pd.concat([runs["real-A-tbill"][3], runs["real-B-tbill"][3]]).to_csv(os.path.join(OUT_DIR, "trades.csv"), index=False)
    pd.concat([runs["ext-A-tbill"][3], runs["ext-B-tbill"][3]]).to_csv(os.path.join(OUT_DIR, "trades_extended.csv"), index=False)
    pd.concat(all_sleeves).to_csv(os.path.join(OUT_DIR, "sqqq_trades.csv"), index=False)

    # validation / cross-check
    val = validate_synthetics(m)
    rh = robinhood_check(m)
    # sensitivity
    sens_html = "<p>Skipped (--no-sensitivity).</p>"
    if not args.no_sensitivity:
        oat_r, grid_r = sensitivity(m, inst_real, REAL_START)
        oat_e, grid_e = sensitivity(m, inst_ext, EXT_START)
        base_r = metrics(runs["real-A-tbill"][2]["equity"], m.rf_annual, cfg)
        base_e = metrics(runs["ext-A-tbill"][2]["equity"], m.rf_annual, cfg)
        oat = oat_r[["param", "value", "base"]].copy()
        oat["CAGR 2015-"] = oat_r["CAGR"]; oat["Max DD 2015-"] = oat_r["Max DD"]
        oat["CAGR 2000-"] = oat_e["CAGR"].values; oat["Max DD 2000-"] = oat_e["Max DD"].values
        oat["value"] = [f"{v:.0%}" if p == "correction_dd" else f"{v:g}" for p, v in zip(oat["param"], oat["value"])]
        oat["base"] = oat["base"].map(lambda b: "◀ spec" if b else "")
        grid_r.to_csv(os.path.join(OUT_DIR, "sensitivity_grid_real.csv"), index=False)
        grid_e.to_csv(os.path.join(OUT_DIR, "sensitivity_grid_extended.csv"), index=False)
        def rng(g):
            return (f"CAGR {pct(g['CAGR'].min())} to {pct(g['CAGR'].max())} (median {pct(g['CAGR'].median())}); "
                    f"max DD {pct(g['Max DD'].min())} to {pct(g['Max DD'].max())} (median {pct(g['Max DD'].median())})")
        sens_html = (f"<img src='data:image/png;base64,{chart_sensitivity(grid_r, grid_e, base_r, base_e)}'>"
                     + "<h3>One parameter at a time (Variant A, T-bill cash; others at spec values)</h3>"
                     + html_table(oat, {c: pct for c in ["CAGR 2015-", "Max DD 2015-", "CAGR 2000-", "Max DD 2000-"]})
                     + f"<p><b>Full 3×3×3×3 grid, 81 combos.</b> Real 2015-: {rng(grid_r)}.<br>Extended 2000-: {rng(grid_e)}.</p>")
        SENS_SUMMARY.update(real=grid_r, ext=grid_e, oat_r=oat_r, oat_e=oat_e)

    d_cur, reg_cur = runs["real-A-tbill"][0], runs["real-A-tbill"][1]
    cur_head, cur_tbl = current_state(d_cur, reg_cur, cfg)

    html = build_html(sections, val, rh, sens_html, cur_head, cur_tbl, data_notes, m, runs)
    with open(os.path.join(OUT_DIR, "regime_backtest_report.html"), "w") as f:
        f.write(html)
    # console summary
    for p in ["real", "ext"]:
        for k, s in sections[p]["curves"].items():
            mt = metrics(s, m.rf_annual, cfg)
            print(f"{p:4s} {k:36s} CAGR {mt['CAGR'] * 100:6.1f}%  MDD {mt['Max DD'] * 100:6.1f}%  Sharpe {mt['Sharpe']:.2f}")
        for k, st in sections[p]["sleeves"].items():
            print(p, k, sleeve_scorecard(st))
    print(val.to_string())
    if not rh.empty:
        print(rh[rh["Diff %"].abs() > 0.5].to_string())
    print("Report:", os.path.join(OUT_DIR, "regime_backtest_report.html"))
    SUMMARY.update(sections=sections, val=val, rh=rh, current=(cur_head, cur_tbl))


SENS_SUMMARY: dict = {}
SUMMARY: dict = {}
VERDICT_FILE = os.path.join(HERE, "verdict.html")      # hand-written verdict, kept separate from the code
ASSUMPTIONS_FILE = os.path.join(HERE, "assumptions.html")


def build_html(sections, val, rh, sens_html, cur_head, cur_tbl, notes, m, runs) -> str:
    verdict = open(VERDICT_FILE).read() if os.path.exists(VERDICT_FILE) else "<p>(verdict.html not found)</p>"
    assumptions = open(ASSUMPTIONS_FILE).read() if os.path.exists(ASSUMPTIONS_FILE) else ""
    R, E = sections["real"], sections["ext"]
    rh_html = "<p>No Robinhood spot-check file found.</p>"
    if not rh.empty:
        bad = rh[rh["Diff %"].abs() > 0.5]
        rh_html = (f"<p>{len(rh)} closes compared ({rh['Ticker'].nunique()} tickers × ~10 random dates). "
                   f"<b>{len(bad)}</b> differ by more than 0.5%.</p>"
                   + (html_table(bad, {"Robinhood": lambda x: num(x, 4), "Yahoo": lambda x: num(x, 4), "Diff %": lambda x: num(x, 2)}) if len(bad) else "")
                   + "<details><summary>All comparisons</summary>"
                   + html_table(rh, {"Robinhood": lambda x: num(x, 4), "Yahoo": lambda x: num(x, 4), "Diff %": lambda x: num(x, 3)})
                   + "</details>")
    valfmt = {c: pct for c in ["Tracking error (ann.)", "Real total return", "Synthetic total return", "Real CAGR", "Synthetic CAGR"]}
    valfmt["Correlation"] = lambda x: num(x, 4)
    asof = m.idx[-1].date()
    def period_block(S, key):
        return f"""
<h2>{S['title']}</h2>
<img src='data:image/png;base64,{S['eq_img']}'>
<img src='data:image/png;base64,{S['reg_img']}'>
<p>Time in regime: {S['share']}</p>
<img src='data:image/png;base64,{S['sqqq_img']}'>
<img src='data:image/png;base64,{S['sleeve_bar']}'>
<h3>Metrics (cash earns 3-month T-bill)</h3>{S['metrics']}
<h3>Same runs with 0% on cash</h3>{S['metrics0']}
<h3>SQQQ sleeve scorecard (judged on its own; returns are SQQQ fill-to-fill, not portfolio impact)</h3>{S['score']}
<h3>Crisis windows (return, and max drawdown inside the window)</h3>{S['crisis']}
<h3>Taxable-account diagnostics (rough; position = an instrument going from 0 to held to 0)</h3>{S['tax']}
"""
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>QQQ 4-regime rotation backtest</title>
<meta name='claude:search' content='A backtest report for a rules-based QQQ regime rotation strategy that switches between SPMO, TQQQ, cash and SQQQ. It opens with a plain-English verdict, followed by log-scale equity curves, drawdown charts, regime-shaded price charts, SQQQ trade markers, metrics tables, crisis windows, a sensitivity grid and the current regime status.'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<style>{CSS}</style></head><body>
<h1>QQQ 4-regime rotation: SPMO / TQQQ / cash / SQQQ</h1>
<p class='sub'>Backtest through the {asof} close. Research for Evan to judge, not advice. Signals: QQQ, VIX, VIX3M daily closes; fills at next open; 5 bps slippage per side.</p>
<div class='verdict'>{verdict}</div>
{period_block(R, 'real')}
{period_block(E, 'ext')}
<h2>Sensitivity (not an optimisation)</h2>
{sens_html}
<h2>Current state</h2>
{cur_head}
{html_table(cur_tbl)}
<h2>Data checks</h2>
<h3>Synthetic TQQQ / SQQQ vs the real funds, 2010 →</h3>
<img src='data:image/png;base64,{chart_synth(m)}'>
{html_table(val, valfmt)}
<p class='small'>Synthetic TQQQ: <code>3·r<sub>QQQ</sub> − (0.86% + 2·T-bill)/252</code>. Synthetic SQQQ: <code>−3·r<sub>QQQ</sub> − 0.95%/252 + T-bill/252</code>. Both reset daily at the close; the synthetic open is <code>prev close × (1 ± 3 × QQQ overnight return)</code>. T-bill = prior day's ^IRX.</p>
<h3>Robinhood cross-check (split-adjusted closes)</h3>
{rh_html}
<h2>Assumptions and spec interpretations</h2>
{assumptions}
<p class='small'>VIX3M history starts {notes.get('vix3m_start')}; before that the VIX/VIX3M condition is skipped. Generated by regime_backtest.py.</p>
</body></html>"""


if __name__ == "__main__":
    main()

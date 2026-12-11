#!/usr/bin/env python3
"""
TQQQ 200D trend + ATR trailing exit on big winners. The rules are pre-registered in TQQQ_TREND_SPEC.md
(commit f16b01b, before this file was run).

    python tqqq_trend.py          # writes output/tqqq_trend/*

Signal at day t's close; fill at t+1's open (real TQQQ) or t+1's close (synthetic 1985+).
Research only, not advice.
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import regime_backtest as rb

# =============================================================================
# CONFIG (fixed by TQQQ_TREND_SPEC.md)
# =============================================================================
@dataclass(frozen=True)
class P:
    sma_len: int = 200
    atr_len: int = 14
    activation: float = 0.50       # trail arms once highest close since entry >= +50% over entry fill
    atr_mult: float = 3.0          # stop = highest close since entry - 3 x ATR(14)
    reentry: str = "breakout"      # after an ATR exit: "breakout" (close > 200D and > prior 20-day high) or "cross"
    breakout_len: int = 20
    use_atr: bool = True
    slippage_bps: float = 5.0
    use_tbill: bool = True
    tqqq_er: float = 0.0086


BASE = P()
OUT = os.path.join(rb.OUT_DIR, "tqqq_trend")
NDX_CACHE = os.path.join(rb.HERE, "data_cache_ndx.pkl")
QQQ_SPLICE = "1999-03-10"
SENS = {"activation": [0.25, 0.50, 1.00], "atr_mult": [2.0, 3.0, 4.0, 5.0], "reentry": ["breakout", "cross"]}
WINDOWS = [("Synthetic 1986–1999", "1986-01-01", "1999-12-31"), ("Synthetic 2000–2009", "2000-01-01", "2009-12-31"),
           ("Synthetic 2010 →", "2010-01-01", None)]
COL = {"200D + ATR trail (spec)": "#1f4e9c", "Pure 200D (no ATR)": "#e07b39", "TQQQ on QQQ-200D signal": "#7b4fb0",
       "B&H TQQQ": "#d9534f", "B&H QQQ / Nasdaq-100": "#888888"}


# =============================================================================
# DATA
# =============================================================================
@dataclass
class Series:
    idx: pd.DatetimeIndex
    c: np.ndarray      # signal close (split-adjusted)
    h: np.ndarray
    l: np.ndarray
    pc: np.ndarray     # return series close (adjusted)
    po: np.ndarray     # return series open (adjusted); NaN if not available
    rf: np.ndarray     # annual T-bill, prior day
    under: np.ndarray  # underlying adjusted close (for B&H)
    qsig: np.ndarray   # QQQ / NDX close for QQQ-200D signal variant


def real_series(raw) -> Series:
    t = lambda f, k: raw[f][k]
    idx = t("Close", "TQQQ").dropna().index
    g = lambda f, k: t(f, k).reindex(idx)
    c, ac, o, h, l = g("Close", "TQQQ"), g("Adj Close", "TQQQ"), g("Open", "TQQQ"), g("High", "TQQQ"), g("Low", "TQQQ")
    po = (o * ac / c).where(o > 0, ac.shift(1))
    rf = (g("Close", "^IRX").ffill() / 100).shift(1).fillna(0)
    return Series(idx, c.values, h.values, l.values, ac.values, po.values, rf.values,
                  g("Adj Close", "QQQ").values, g("Close", "QQQ").values)


def synthetic_series(raw, ndx_raw, p: P = BASE) -> Series:
    nc, nh, nl = ndx_raw["Close"]["^NDX"].dropna(), ndx_raw["High"]["^NDX"], ndx_raw["Low"]["^NDX"]
    idx = nc.index
    q = lambda f: raw[f]["QQQ"].reindex(idx)
    qc, qac, qh, ql = q("Close"), q("Adj Close"), q("High"), q("Low")
    adj = qac / qc
    use_q = (idx > pd.Timestamp(QQQ_SPLICE)) & qac.notna() & qac.shift(1).notna()
    uc = np.where(use_q, qac, nc)                     # level jumps at the splice; only ratios are used below
    uh = np.where(use_q, qh * adj, nh.reindex(idx))
    ul = np.where(use_q, ql * adj, nl.reindex(idx))
    prev = pd.Series(np.where(use_q, qac.shift(1), nc.shift(1)), index=idx)  # previous close in the same source
    r = uc / prev.values - 1
    hr, lr = uh / prev.values - 1, ul / prev.values - 1
    rf = (ndx_raw["Close"]["^IRX"].reindex(idx).ffill() / 100).shift(1).fillna(0).values
    n = len(idx)
    c = np.empty(n); h = np.empty(n); l = np.empty(n); und = np.empty(n)
    c[0] = h[0] = l[0] = 100.0; und[0] = 100.0
    for i in range(1, n):
        ri = 0.0 if np.isnan(r[i]) else r[i]
        c[i] = c[i - 1] * (1 + 3 * ri - (p.tqqq_er + 2 * rf[i]) / 252)
        h[i] = max(c[i - 1] * (1 + 3 * (hr[i] if not np.isnan(hr[i]) else ri)), c[i])
        l[i] = max(min(c[i - 1] * (1 + 3 * (lr[i] if not np.isnan(lr[i]) else ri)), c[i]), 1e-9)
        und[i] = und[i - 1] * (1 + ri)
    return Series(idx, c, h, l, c, np.full(n, np.nan), rf, und, und)


def atr(h, l, c, n):
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().values


# =============================================================================
# ENGINE
# =============================================================================
def backtest(s: Series, p: P, fill: str = "open", trend_close=None, start=None):
    """Single-asset long/flat. Returns (equity Series, trades DataFrame, in-position bool Series)."""
    tc = s.c if trend_close is None else trend_close
    sma = pd.Series(tc).rolling(p.sma_len).mean().values
    a = atr(s.h, s.l, s.c, p.atr_len)
    prior_hi = pd.Series(s.c).shift(1).rolling(p.breakout_len).max().values
    slip = p.slippage_bps / 1e4
    rfd = s.rf / 252 if p.use_tbill else np.zeros(len(s.idx))
    i0 = int(np.argmax(~np.isnan(sma))) if start is None else max(int(np.searchsorted(s.idx, pd.Timestamp(start))), int(np.argmax(~np.isnan(sma))))
    n = len(s.idx)
    eq = np.full(n, np.nan)
    inpos = np.zeros(n, bool)
    E = 1.0
    pos = False
    pending = None            # ("buy"|"sell", reason)
    entry_px = hc = 0.0
    armed = False
    last_exit = None
    need_reset = False
    trades = []
    cur = None
    for i in range(i0, n):
        # ---- execute pending order at today's fill
        if i > i0:
            if pending and fill == "open":
                if pending[0] == "buy":
                    E *= (1 - slip) * s.pc[i] / s.po[i]
                    pos, entry_px, hc, armed = True, s.po[i] * s.c[i] / s.pc[i], 0.0, False
                    cur = {"entry_date": s.idx[i].date(), "entry_px": entry_px, "mfe": 0.0, "armed": False}
                else:
                    E *= s.po[i] / s.pc[i - 1] * (1 - slip)
                    E *= 1 + rfd[i]
                    pos = False
                    xp = s.po[i] * s.c[i] / s.pc[i]
                    cur.update(exit_date=s.idx[i].date(), exit_px=xp, ret=xp / cur["entry_px"] - 1, exit_reason=pending[1],
                               days=int(np.busday_count(cur["entry_date"], s.idx[i].date())))
                    trades.append(cur)
                pending = None
            elif pending and fill == "close":
                if pending[0] == "buy":
                    E *= (1 + rfd[i]) * (1 - slip)
                    pos, entry_px, hc, armed = True, s.c[i], 0.0, False
                    cur = {"entry_date": s.idx[i].date(), "entry_px": entry_px, "mfe": 0.0, "armed": False}
                else:
                    E *= s.pc[i] / s.pc[i - 1] * (1 - slip)
                    pos = False
                    cur.update(exit_date=s.idx[i].date(), exit_px=s.c[i], ret=s.c[i] / cur["entry_px"] - 1,
                               exit_reason=pending[1], days=int(np.busday_count(cur["entry_date"], s.idx[i].date())))
                    trades.append(cur)
                pending = None
            elif pos:
                E *= s.pc[i] / s.pc[i - 1]
            else:
                E *= 1 + rfd[i]
        eq[i] = E
        inpos[i] = pos
        # ---- signals at today's close
        above = tc[i] > sma[i]
        if pos:
            hc = max(hc, s.c[i])
            cur["mfe"] = max(cur["mfe"], hc / entry_px - 1)
            if p.use_atr and not armed and hc / entry_px - 1 >= p.activation:
                armed = True; cur["armed"] = True
            if not above:
                pending, last_exit = ("sell", "200D"), "200D"
            elif p.use_atr and armed and s.c[i] < hc - p.atr_mult * a[i]:
                pending, last_exit = ("sell", "ATR trail"), "ATR"
                need_reset = p.reentry == "cross"
        else:
            if not above:
                need_reset = False
            if i == i0 and above:
                go = True
            elif last_exit == "ATR":
                go = above and (not need_reset) and (p.reentry == "cross" or s.c[i] > prior_hi[i])
            else:
                go = above
            if go:
                pending = ("buy", "")
    if pos and cur is not None:
        cur.update(exit_date=None, exit_px=s.c[-1], ret=s.c[-1] / cur["entry_px"] - 1, exit_reason="open",
                   days=int(np.busday_count(cur["entry_date"], s.idx[-1].date())))
        trades.append(cur)
    e = pd.Series(eq, index=s.idx).dropna()
    return e, pd.DataFrame(trades), pd.Series(inpos, index=s.idx).loc[e.index]


def buyhold(px: np.ndarray, idx, start_ts) -> pd.Series:
    s = pd.Series(px, index=idx).loc[start_ts:]
    return s / s.iloc[0]


# =============================================================================
# STATS
# =============================================================================
def met(eq, rf_series, use_tbill=True):
    return rb.metrics(eq, rf_series, replace(rb.CFG, use_tbill=use_tbill))


def trade_stats(tr: pd.DataFrame, eq: pd.Series, inpos: pd.Series) -> dict:
    if tr.empty:
        return {}
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    closed = tr[tr.exit_reason != "open"]
    w, lo = closed[closed.ret > 0], closed[closed.ret <= 0]
    wash = 0
    ent = pd.to_datetime(tr.entry_date)
    for _, r in lo.iterrows():
        nxt = ent[ent > pd.Timestamp(r.exit_date)]
        if len(nxt) and (nxt.iloc[0] - pd.Timestamp(r.exit_date)).days <= 30:
            wash += 1
    return {"Trades": len(tr), "Trades/yr": len(tr) / yrs, "Win rate": len(w) / max(len(closed), 1),
            "Avg win": w.ret.mean() if len(w) else np.nan, "Avg loss": lo.ret.mean() if len(lo) else np.nan,
            "Profit factor": (w.ret.sum() / -lo.ret.sum()) if len(lo) and lo.ret.sum() < 0 else np.nan,
            "Avg hold (days)": tr.days.mean(), "Time invested": inpos.mean(),
            "Held < 1 yr": (closed.days < 252).mean() if len(closed) else np.nan,
            "Loss exits re-bought ≤30d": wash, "ATR exits": int((tr.exit_reason == "ATR trail").sum())}


def bootstrap(daily: pd.Series, n_paths=2000, years=10, block=60, seed=7):
    rng = np.random.default_rng(seed)
    r = daily.dropna().values
    L = 252 * years
    cagr, mdd = np.empty(n_paths), np.empty(n_paths)
    for k in range(n_paths):
        out = np.empty(0)
        while len(out) < L:
            s = rng.integers(0, len(r) - block)
            out = np.concatenate([out, r[s:s + block]])
        path = np.cumprod(1 + out[:L])
        cagr[k] = path[-1] ** (1 / years) - 1
        mdd[k] = (path / np.maximum.accumulate(path) - 1).min()
    return cagr, mdd


# =============================================================================
# CHARTS
# =============================================================================
def ch_equity(curves, title):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for k, s in curves.items():
        s = s / s.iloc[0]
        ax.plot(s.index, s, label=f"{k} ({s.iloc[-1]:,.0f}x)" if s.iloc[-1] >= 10 else f"{k} ({s.iloc[-1]:,.2f}x)",
                color=COL.get(k), lw=2 if "spec" in k else 1.1)
        ax2.plot(s.index, (s / s.cummax() - 1) * 100, color=COL.get(k), lw=1.4 if "spec" in k else 0.9)
    ax.set_yscale("log"); ax.legend(loc="upper left", fontsize=8); ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel("Growth of $1 (log)"); ax2.set_ylabel("Drawdown %"); ax2.set_title("Underwater", loc="left", fontsize=9)
    fig.tight_layout()
    return rb.fig_to_b64(fig)


def ch_trades(s: Series, tr: pd.DataFrame, title, start):
    px = pd.Series(s.c, index=s.idx).loc[start:]
    sma = pd.Series(s.c, index=s.idx).rolling(200).mean().loc[start:]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(px.index, px, color="black", lw=0.8, label="TQQQ (split-adj.)")
    ax.plot(sma.index, sma, color="#e07b39", lw=1, ls="--", label="200D SMA")
    for _, r in tr.iterrows():
        e = pd.Timestamp(r.entry_date); x = pd.Timestamp(r.exit_date) if r.exit_date is not None and pd.notna(r.exit_date) else px.index[-1]
        ax.axvspan(e, x, color="#2e9e5b" if r.ret > 0 else "#d9534f", alpha=0.13, lw=0)
        ax.scatter([e], [px.asof(e)], marker="^", color="#2e9e5b", s=26, zorder=5)
        if r.exit_reason != "open":
            ax.scatter([x], [px.asof(x)], marker="v", s=34, zorder=5,
                       color="#1f4e9c" if r.exit_reason == "ATR trail" else "#d9534f")
    ax.set_yscale("log"); ax.set_title(title, loc="left", fontweight="bold")
    ax.scatter([], [], marker="^", color="#2e9e5b", label="buy"); ax.scatter([], [], marker="v", color="#d9534f", label="sell: 200D")
    ax.scatter([], [], marker="v", color="#1f4e9c", label="sell: ATR trail")
    ax.legend(loc="upper left", fontsize=8, ncol=5)
    fig.tight_layout()
    return rb.fig_to_b64(fig)


def ch_years(curves):
    df = pd.DataFrame({k: v.resample("YE").last() for k, v in curves.items()})
    first = pd.DataFrame({k: v.iloc[:1] for k, v in curves.items()})
    yr = pd.concat([first, df]).pct_change().iloc[1:]
    yr.index = yr.index.year
    yr = yr[~yr.index.duplicated(keep="last")]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = 0.8 / len(curves)
    for j, k in enumerate(curves):
        ax.bar(np.arange(len(yr)) + j * w, (yr[k] * 100).clip(-100, 300), w, label=k, color=COL.get(k))
    ax.set_xticks(np.arange(len(yr)) + 0.4 - w / 2); ax.set_xticklabels(yr.index, fontsize=8)
    ax.axhline(0, color="black", lw=0.6); ax.set_ylabel("Calendar-year return %"); ax.legend(fontsize=8, ncol=3)
    ax.set_title("Year by year (real TQQQ)", loc="left", fontweight="bold")
    fig.tight_layout()
    return rb.fig_to_b64(fig), yr


def ch_heat(grids):
    fig, axes = plt.subplots(1, len(grids), figsize=(12, 3.6))
    for ax, (ttl, g, base) in zip(axes, grids):
        sub = g[g.reentry == "breakout"].pivot(index="activation", columns="atr_mult", values="Calmar")
        im = ax.imshow(sub.values, cmap="RdYlGn", vmin=min(sub.values.min(), base), vmax=max(sub.values.max(), base) + 1e-9)
        for (a, b), v in np.ndenumerate(sub.values):
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(sub.columns))); ax.set_xticklabels([f"{x:g}×" for x in sub.columns])
        ax.set_yticks(range(len(sub.index))); ax.set_yticklabels([f"+{x:.0%}" for x in sub.index])
        ax.set_xlabel("ATR multiple"); ax.set_ylabel("Activation"); ax.grid(False)
        ax.set_title(f"{ttl}: Calmar (pure 200D = {base:.2f})", loc="left", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return rb.fig_to_b64(fig)


def ch_boot(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
    for k, (cg, md) in res.items():
        axes[0].hist(cg * 100, bins=60, alpha=0.45, color=COL.get(k), label=k, density=True)
        axes[1].hist(md * 100, bins=60, alpha=0.45, color=COL.get(k), label=k, density=True)
    axes[0].set_title("10-year CAGR, block bootstrap of 1986→ synthetic", loc="left", fontsize=9, fontweight="bold")
    axes[1].set_title("10-year max drawdown", loc="left", fontsize=9, fontweight="bold")
    axes[0].set_xlabel("CAGR %"); axes[1].set_xlabel("Max DD %"); axes[0].legend(fontsize=7)
    fig.tight_layout()
    return rb.fig_to_b64(fig)


# =============================================================================
# MAIN
# =============================================================================
def mrow(name, eq, rf, extra=None, use_tbill=True):
    m = met(eq, rf, use_tbill)
    return {"Series": name, "CAGR": m["CAGR"], "Max DD": m["Max DD"], "Vol": m["Vol"], "Sharpe": m["Sharpe"],
            "Calmar": m["Calmar"], "Worst year": f"{rb.pct(m['Worst year'])} ({m['Worst year label']})",
            "Worst month": f"{rb.pct(m['Worst month'])} ({m['Worst month label']})", **(extra or {})}


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = rb.drop_incomplete_today(rb.load_raw())
    ndx_raw = pd.read_pickle(NDX_CACHE) if os.path.exists(NDX_CACHE) else None
    if ndx_raw is None:
        import yfinance as yf
        ndx_raw = yf.download(["^NDX", "^IRX"], start="1985-01-01", progress=False, auto_adjust=False, actions=False)
        ndx_raw.to_pickle(NDX_CACHE)
    ndx_raw = ndx_raw.loc[:raw.index[-1]]
    R = real_series(raw)
    S = synthetic_series(raw, ndx_raw)
    rfR = pd.Series(R.rf, index=R.idx).shift(-1).fillna(0)   # rb.metrics shifts rf by one day itself
    rfS = pd.Series(S.rf, index=S.idx).shift(-1).fillna(0)
    pct, num = rb.pct, rb.num
    out = {}

    # ---------- REAL
    spec_eq, spec_tr, spec_in = backtest(R, BASE, "open")
    st = spec_eq.index[0]
    pure_eq, pure_tr, pure_in = backtest(R, replace(BASE, use_atr=False), "open")
    qsig_eq, qsig_tr, qsig_in = backtest(R, replace(BASE, use_atr=False), "open", trend_close=R.qsig)
    spec_close_eq, _, _ = backtest(R, BASE, "close")
    pure_close_eq, _, _ = backtest(R, replace(BASE, use_atr=False), "close")
    spec0_eq, _, _ = backtest(R, replace(BASE, use_tbill=False), "open")
    real_curves = {"200D + ATR trail (spec)": spec_eq, "Pure 200D (no ATR)": pure_eq.loc[st:],
                   "TQQQ on QQQ-200D signal": qsig_eq.loc[st:], "B&H TQQQ": buyhold(R.pc, R.idx, st),
                   "B&H QQQ / Nasdaq-100": buyhold(R.under, R.idx, st)}
    real_rows = [mrow(k, v, rfR) for k, v in real_curves.items()]
    real_rows.append(mrow("Spec, fills at next CLOSE", spec_close_eq, rfR))
    real_rows.append(mrow("Pure 200D, fills at next CLOSE", pure_close_eq, rfR))
    real_rows.append(mrow("Spec, 0% on cash", spec0_eq, rfR, use_tbill=False))
    ts_rows = [{"Rule": k, **trade_stats(t, e, inn)} for k, t, e, inn in
               [("200D + ATR trail (spec)", spec_tr, spec_eq, spec_in), ("Pure 200D (no ATR)", pure_tr, pure_eq, pure_in),
                ("TQQQ on QQQ-200D signal", qsig_tr, qsig_eq, qsig_in)]]
    yr_img, yr = ch_years({k: real_curves[k] for k in ["200D + ATR trail (spec)", "Pure 200D (no ATR)", "B&H TQQQ"]})

    # ---------- SYNTHETIC
    s_spec, s_spec_tr, s_spec_in = backtest(S, BASE, "close")
    s0 = s_spec.index[0]
    s_pure, s_pure_tr, s_pure_in = backtest(S, replace(BASE, use_atr=False), "close")
    s_qsig, s_qsig_tr, s_qsig_in = backtest(S, replace(BASE, use_atr=False), "close", trend_close=S.qsig)
    syn_curves = {"200D + ATR trail (spec)": s_spec, "Pure 200D (no ATR)": s_pure.loc[s0:],
                  "TQQQ on QQQ-200D signal": s_qsig.loc[s0:], "B&H TQQQ": buyhold(S.pc, S.idx, s0),
                  "B&H QQQ / Nasdaq-100": buyhold(S.under, S.idx, s0)}
    syn_rows = [mrow(k, v, rfS) for k, v in syn_curves.items()]
    win_rows, judge = [], []
    # real window judged too
    cr = lambda e, rf: met(e, rf)["Calmar"]
    judge.append(("Real TQQQ 2010 →", cr(spec_eq, rfR), cr(real_curves["Pure 200D (no ATR)"], rfR)))
    for name, a, b in WINDOWS:
        row = {"Window": name}
        for k, v in syn_curves.items():
            w = v.loc[a:b]
            mm = met(w, rfS)
            row[k] = f"{pct(mm['CAGR'])} / {pct(mm['Max DD'], 0)}"
        win_rows.append(row)
        judge.append((name, cr(s_spec.loc[a:b], rfS), cr(s_pure.loc[a:b], rfS)))
    s_ts = [{"Rule": k, **trade_stats(t, e, inn)} for k, t, e, inn in
            [("200D + ATR trail (spec)", s_spec_tr, s_spec, s_spec_in), ("Pure 200D (no ATR)", s_pure_tr, s_pure, s_pure_in),
             ("TQQQ on QQQ-200D signal", s_qsig_tr, s_qsig, s_qsig_in)]]

    # ---------- SENSITIVITY
    grids = []
    sens_rows = []
    for lab, ser, fill, rf, pure_c in [("Real TQQQ", R, "open", rfR, cr(real_curves["Pure 200D (no ATR)"], rfR)),
                                       ("Synthetic 1986→", S, "close", rfS, cr(s_pure, rfS))]:
        g = []
        for combo in itertools.product(*SENS.values()):
            pp = replace(BASE, **dict(zip(SENS.keys(), combo)))
            e, t, _ = backtest(ser, pp, fill)
            mm = met(e, rf)
            g.append({**dict(zip(SENS.keys(), combo)), "CAGR": mm["CAGR"], "Max DD": mm["Max DD"], "Calmar": mm["Calmar"],
                      "ATR exits": int((t.exit_reason == "ATR trail").sum()) if len(t) else 0})
        g = pd.DataFrame(g)
        g.to_csv(os.path.join(OUT, f"sensitivity_{lab.split()[0].lower()}.csv"), index=False)
        grids.append((lab, g, pure_c))
        sens_rows.append({"Test": lab, "Pure 200D Calmar": f"{pure_c:.2f}",
                          "Grid Calmar range": f"{g.Calmar.min():.2f} – {g.Calmar.max():.2f}",
                          "Combos beating pure 200D": f"{(g.Calmar > pure_c).sum()}/{len(g)}",
                          "CAGR range": f"{pct(g.CAGR.min())} – {pct(g.CAGR.max())}",
                          "Max DD range": f"{pct(g['Max DD'].min())} – {pct(g['Max DD'].max())}"})

    # ---------- BOOTSTRAP + worst days
    boot = {k: bootstrap(syn_curves[k].pct_change()) for k in ["200D + ATR trail (spec)", "Pure 200D (no ATR)", "B&H TQQQ"]}
    boot_rows = [{"Series": k, "CAGR 5th pct": np.percentile(c, 5), "CAGR median": np.median(c), "CAGR 95th pct": np.percentile(c, 95),
                  "P(CAGR < 0)": (c < 0).mean(), "Max DD median": np.median(m), "Max DD 5th pct (bad case)": np.percentile(m, 5),
                  "P(max DD worse than −50%)": (m < -0.5).mean()} for k, (c, m) in boot.items()]
    worst = s_spec.pct_change().nsmallest(5)
    worst_df = pd.DataFrame({"Date": [d.date() for d in worst.index], "Strategy day": worst.values,
                             "Nasdaq-100 day": [S.under[S.idx.get_loc(d)] / S.under[S.idx.get_loc(d) - 1] - 1 for d in worst.index]})

    # ---------- CURRENT STATE (real)
    sma = pd.Series(R.c).rolling(200).mean().values
    a = atr(R.h, R.l, R.c, 14)
    last = len(R.idx) - 1
    in_now = bool(spec_in.iloc[-1])
    open_tr = spec_tr.iloc[-1] if len(spec_tr) and spec_tr.iloc[-1].exit_reason == "open" else None
    cur = (f"<p class='big'>As of the {R.idx[-1].date()} close: TQQQ {R.c[last]:.2f} vs 200D {sma[last]:.2f} "
           f"({(R.c[last] / sma[last] - 1) * 100:+.1f}%). ATR(14) = {a[last]:.2f} ({a[last] / R.c[last] * 100:.1f}% of price). "
           f"The spec rule is <b>{'IN TQQQ' if in_now else 'in CASH'}</b>. ")
    if in_now and open_tr is not None:
        cur += f"Entered {open_tr.entry_date} at {open_tr.entry_px:.2f}; open gain {open_tr.ret * 100:+.1f}%."
    else:
        last_t = spec_tr.iloc[-1]
        cur += f"Last exit: {last_t.exit_date} ({last_t.exit_reason}). It re-enters after a close above the 200D ({sma[last]:.2f})."
    cur += "</p>"

    # ---------- write CSVs
    spec_tr.to_csv(os.path.join(OUT, "trades_real_spec.csv"), index=False)
    pure_tr.to_csv(os.path.join(OUT, "trades_real_pure200.csv"), index=False)
    s_spec_tr.to_csv(os.path.join(OUT, "trades_synthetic_spec.csv"), index=False)
    pd.DataFrame({"tqqq_close": R.c, "sma200": sma, "atr14": a}, index=R.idx).join(
        pd.DataFrame({"in_position_spec": spec_in, "equity_spec": spec_eq, "equity_pure200": pure_eq})).round(4).to_csv(
        os.path.join(OUT, "daily_real.csv"), index_label="date")

    # ---------- report
    fmt = {c: pct for c in ["CAGR", "Max DD", "Vol"]}
    tsfmt = {"Win rate": pct, "Avg win": pct, "Avg loss": pct, "Time invested": lambda x: pct(x, 0), "Held < 1 yr": lambda x: pct(x, 0),
             "Trades/yr": lambda x: num(x, 1), "Avg hold (days)": lambda x: num(x, 0), "Profit factor": lambda x: num(x, 2)}
    judge_df = pd.DataFrame([{"Window": w, "Calmar with ATR": f"{a_:.2f}", "Calmar pure 200D": f"{b_:.2f}",
                              "ATR better?": "✅" if a_ > b_ else "❌"} for w, a_, b_ in judge])
    bootfmt = {c: pct for c in ["CAGR 5th pct", "CAGR median", "CAGR 95th pct", "P(CAGR < 0)", "Max DD median",
                                "Max DD 5th pct (bad case)", "P(max DD worse than −50%)"]}
    ttr = spec_tr.copy()
    ttr["ret"] = ttr.ret.map(lambda x: pct(x)); ttr["mfe"] = ttr.mfe.map(lambda x: pct(x, 0))
    ttr["entry_px"] = ttr.entry_px.map(lambda x: num(x, 2)); ttr["exit_px"] = ttr.exit_px.map(lambda x: num(x, 2))
    verdict = open(os.path.join(rb.HERE, "tqqq_trend_verdict.html")).read() if os.path.exists(os.path.join(rb.HERE, "tqqq_trend_verdict.html")) else "<p>(verdict pending)</p>"
    spec = open(os.path.join(rb.HERE, "TQQQ_TREND_SPEC.md")).read().replace("<", "&lt;")
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>TQQQ 200-day trend with ATR trailing stop</title>
<meta name='claude:search' content='Backtest report for a TQQQ trend-following rule: hold TQQQ above its 200-day moving average, exit below it, with an ATR chandelier trailing stop on large winners. Shows equity curves, trade markers, yearly returns, a sensitivity heatmap, a bootstrap of ten-year outcomes and a list of test-quality caveats.'>
<meta name='viewport' content='width=device-width,initial-scale=1'><style>{rb.CSS}</style></head><body>
<h1>TQQQ: 200-day trend with an ATR trailing stop on big winners</h1>
<p class='sub'>Through the {R.idx[-1].date()} close. The rules were pre-registered in <code>TQQQ_TREND_SPEC.md</code> (commit f16b01b) before the first run. Research for Evan to judge, not advice.</p>
<div class='verdict'>{verdict}</div>
<h2>Real TQQQ, {st.date()} →</h2>
<img src='data:image/png;base64,{ch_equity(real_curves, "Real TQQQ: equity and drawdown")}'>
<img src='data:image/png;base64,{ch_trades(R, spec_tr, "Spec rule trades on TQQQ (shaded green = winning hold, red = losing)", st)}'>
<img src='data:image/png;base64,{yr_img}'>
<h3>Metrics</h3>{rb.html_table(pd.DataFrame(real_rows), fmt)}
<h3>Trade statistics</h3>{rb.html_table(pd.DataFrame(ts_rows), tsfmt)}
<h3>Does the ATR layer help? (pre-registered test: better Calmar in ≥ 3 of 4 windows, and in most of the grid)</h3>{rb.html_table(judge_df)}
<h2>Synthetic TQQQ, {s0.date()} → (Nasdaq-100 ×3, fills at next close)</h2>
<img src='data:image/png;base64,{ch_equity(syn_curves, "Synthetic 3× Nasdaq-100: equity and drawdown")}'>
<h3>Full period</h3>{rb.html_table(pd.DataFrame(syn_rows), fmt)}
<h3>Sub-periods: CAGR / max drawdown</h3>{rb.html_table(pd.DataFrame(win_rows))}
<h3>Trade statistics</h3>{rb.html_table(pd.DataFrame(s_ts), tsfmt)}
<h3>Worst single days for the spec rule (gap risk a 200D filter can't stop)</h3>{rb.html_table(worst_df, {"Strategy day": pct, "Nasdaq-100 day": pct})}
<h2>Sensitivity (24 combos; stability check, not optimisation)</h2>
<img src='data:image/png;base64,{ch_heat([(l, g, b) for l, g, b in grids])}'>
{rb.html_table(pd.DataFrame(sens_rows))}
<h2>What a 10-year stretch could look like (block bootstrap)</h2>
<img src='data:image/png;base64,{ch_boot(boot)}'>
{rb.html_table(pd.DataFrame(boot_rows), bootfmt)}
<p class='small'>2,000 ten-year paths built from 60-day blocks of the synthetic 1986→ daily returns. This shows the spread of outcomes the history implies. It is not a forecast, and it can't produce a crash worse than one already in the data.</p>
<h2>Current state</h2>{cur}
<h2>All real-TQQQ trades (spec rule)</h2>{rb.html_table(ttr[["entry_date", "entry_px", "exit_date", "exit_px", "ret", "mfe", "armed", "exit_reason", "days"]])}
<h2>Pre-registered spec</h2><pre style='white-space:pre-wrap;font-size:12px;background:#f6f8fb;padding:12px;border-radius:6px'>{spec}</pre>
</body></html>"""
    with open(os.path.join(OUT, "tqqq_trend_report.html"), "w") as f:
        f.write(html)

    # console
    pd.set_option("display.width", 220)
    print(pd.DataFrame(real_rows)[["Series", "CAGR", "Max DD", "Sharpe", "Calmar", "Worst year"]].round(3).to_string())
    print(pd.DataFrame(ts_rows).round(3).to_string())
    print(pd.DataFrame(syn_rows)[["Series", "CAGR", "Max DD", "Sharpe", "Calmar", "Worst year"]].round(3).to_string())
    print(pd.DataFrame(win_rows).to_string())
    print(pd.DataFrame(s_ts).round(3).to_string())
    print(judge_df.to_string())
    print(pd.DataFrame(sens_rows).to_string())
    print(pd.DataFrame(boot_rows).round(3).to_string())
    print(worst_df.to_string())
    print(spec_tr.to_string())
    print(cur)


if __name__ == "__main__":
    main()

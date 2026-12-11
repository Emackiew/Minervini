#!/usr/bin/env python3
"""
v2 regime strategy: Leveraged / Unleveraged / Cash. Rules are pre-registered in V2_SPEC.md
(committed before this file was run). Reuses data, engine, metrics and charts from regime_backtest.py.

    python regime_v2.py                  # all three test sets + sensitivity
    python regime_v2.py --no-sensitivity

Outputs (output/v2/): regime_v2_report.html, daily_states_v2_*.csv, trades_v2_*.csv,
criteria_v2.csv, sensitivity_v2_*.csv. Research only, not advice.
"""
from __future__ import annotations

import argparse
import itertools
import os
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import regime_backtest as rb


# =============================================================================
# CONFIG (fixed by V2_SPEC.md; do not tune)
# =============================================================================
@dataclass(frozen=True)
class V2Config:
    sma_fast: int = 50
    sma_slow: int = 200
    band: float = 0.03            # Cash only below 0.97 x 200D
    vol_target: float = 0.20      # L = 0.5 * min(1, vol_target / sigma20)
    vol_len: int = 20
    lev_max: float = 0.5
    lev_step: float = 0.05        # round L down to 5% steps
    confirm_days: int = 3
    min_hold_days: int = 10       # only toward more risk
    stress_ratio: float = 1.0     # VIX/VIX3M > 1 -> de-lever immediately


V2 = V2Config()
OUT = os.path.join(rb.OUT_DIR, "v2")
SPX_START = "1994-01-03"
UPRO_ER = 0.0091
STATES = ["Leveraged", "Unleveraged", "Cash"]
rb.REGIME_COLORS.update({"Leveraged": "#2e9e5b", "Unleveraged": "#8cc7e8", "Cash": "#f2b134"})
rb.SERIES_COLORS.update({"v2": "#1f4e9c", "v1 (no SQQQ)": "#7b4fb0", "Simple 200D rule (LEV/cash)": "#d9534f",
                         "B&H SPY": "#888888", "50/50 SPY/3xSPY monthly": "#c9a227"})
SENS = {"band": [0.0, 0.03, 0.05], "vol_target": [0.15, 0.20, 0.25],
        "confirm_days": [2, 3, 5], "min_hold_days": [5, 10, 20]}


# =============================================================================
# TEST SETS
# =============================================================================
@dataclass
class TestSet:
    key: str
    title: str
    start: str
    m: rb.Market                  # m.qqq_close holds the signal index X (QQQ or SPY)
    inst: dict                    # CORE, LEV (+ v1 names SPMO, TQQQ, SQQQ, QQQ)
    x_name: str
    core_name: str
    lev_name: str
    in_sample: bool


def spx_market(raw: pd.DataFrame) -> rb.Market:
    close, adjc, opn = raw["Close"], raw["Adj Close"], raw["Open"]
    idx = close["SPY"].dropna().index
    s = lambda df, t: df[t].reindex(idx)
    v3 = s(close, "^VIX3M").ffill(limit=5)
    v3[v3.index < v3.first_valid_index()] = np.nan
    m = rb.Market(idx=idx, qqq_close=s(close, "SPY"), vix=s(close, "^VIX").ffill(limit=5), vix3m=v3,
                  rf_annual=(s(close, "^IRX").ffill() / 100).fillna(0.0))
    c, ac, o = s(close, "SPY"), s(adjc, "SPY"), s(opn, "SPY")
    ao = (o * ac / c).where(o > 0, ac.shift(1))
    # synth_leveraged reads adj_close["QQQ"]: point it at SPY for this market
    m.adj_close["QQQ"], m.adj_open["QQQ"], m.sig_close["QQQ"] = ac, ao, c
    m.adj_close["SPY"], m.adj_open["SPY"], m.sig_close["SPY"] = ac, ao, c
    for t in ["UPRO"]:
        m.adj_close[t], m.sig_close[t] = s(adjc, t), s(close, t)
    return m


def build_tests(raw) -> list[TestSet]:
    m, _ = rb.build_market(raw)
    out = []
    for key, mode, start, title, ins in [
        ("qqq_real", "real", rb.REAL_START, "QQQ, real ETFs (2015 →)  [in-sample]", True),
        ("qqq_ext", "ext", rb.EXT_START, "QQQ, extended 2000 → (synthetic TQQQ, SPY proxy for SPMO)  [in-sample]", True),
    ]:
        inst = rb.instruments(m, mode)
        inst = {**inst, "CORE": inst["SPMO"], "LEV": inst["TQQQ"]}
        out.append(TestSet(key, title, start, m, inst, "QQQ", "SPMO", "TQQQ", ins))
    ms = spx_market(raw)
    lc, lo = rb.synth_leveraged(ms, 3.0, UPRO_ER, 2.0, 0.0)
    sc, so = rb.synth_leveraged(ms, -3.0, rb.CFG.sqqq_er, 0.0, 1.0)
    spy = (ms.adj_close["SPY"], ms.adj_open["SPY"], ms.sig_close["SPY"])
    inst = {"CORE": spy, "LEV": (lc, lo, lc), "QQQ": spy, "SPMO": spy, "TQQQ": (lc, lo, lc), "SQQQ": (sc, so, sc)}
    out.append(TestSet("spx_oos", "S&P 500 out-of-sample, 1994 → (SPY core, synthetic 3× SPY)  [main test]",
                       SPX_START, ms, inst, "SPY", "SPY", "3xSPY", False))
    return out


# =============================================================================
# v2 SIGNALS + STATE MACHINE
# =============================================================================
def v2_signals(m: rb.Market, c: V2Config) -> pd.DataFrame:
    x = m.qqq_close
    d = pd.DataFrame(index=m.idx)
    d["x"] = x
    d["sma50"] = x.rolling(c.sma_fast).mean()
    d["sma200"] = x.rolling(c.sma_slow).mean()
    d["vix"], d["vix3m"] = m.vix, m.vix3m
    d["ratio"] = m.vix / m.vix3m
    lr = np.log(x).diff()
    d["sigma20"] = lr.rolling(c.vol_len).std() * np.sqrt(252)
    has_ts = d["ratio"].notna()
    d["trend_up"] = x > d["sma200"]
    d["trend_break"] = x < (1 - c.band) * d["sma200"]
    d["lev_ok"] = (x > d["sma200"]) & (x > d["sma50"]) & (~has_ts | (d["ratio"] < c.stress_ratio))
    d["stress"] = has_ts & (d["ratio"] > c.stress_ratio)
    d["lev_off_slow"] = x < d["sma50"]
    raw_L = c.lev_max * np.minimum(1.0, c.vol_target / d["sigma20"])
    d["L"] = np.floor(raw_L / c.lev_step + 1e-9) * c.lev_step
    d["valid"] = d["sma200"].notna() & d["sigma20"].notna()
    return d


def run_v2(d: pd.DataFrame, c: V2Config) -> pd.Series:
    st = {k: rb.streak(d[k]) for k in ["trend_up", "trend_break", "lev_ok", "lev_off_slow"]}
    stress = d["stress"].to_numpy(bool)
    valid = d["valid"].to_numpy(bool)
    out = np.array([None] * len(d), dtype=object)
    cur, days = None, 0
    for i in range(len(d)):
        if not valid[i]:
            continue
        if cur is None:
            cur = "Leveraged" if d["lev_ok"].iat[i] else ("Unleveraged" if d["trend_up"].iat[i] else "Cash")
            days = 0
        else:
            days += 1
            new = None
            if cur != "Cash" and st["trend_break"][i] >= c.confirm_days:
                new = "Cash"
            elif cur == "Leveraged" and (stress[i] or st["lev_off_slow"][i] >= c.confirm_days):
                new = "Unleveraged"
            elif cur == "Cash" and st["trend_up"][i] >= c.confirm_days and days >= c.min_hold_days:
                new = "Unleveraged"
            elif cur == "Unleveraged" and st["lev_ok"][i] >= c.confirm_days and days >= c.min_hold_days:
                new = "Leveraged"
            if new:
                cur, days = new, 0
        out[i] = cur
    return pd.Series(out, index=d.index, name="state")


def v2_targets(d, state):
    w = pd.DataFrame(0.0, index=d.index, columns=["CORE", "LEV", "CASH"])
    lev = state == "Leveraged"
    w.loc[lev, "LEV"] = d.loc[lev, "L"]
    w.loc[lev, "CORE"] = 1 - d.loc[lev, "L"]
    w.loc[state == "Unleveraged", "CORE"] = 1.0
    w.loc[(state == "Cash") | state.isna(), "CASH"] = 1.0
    force = (state != state.shift()) & state.notna()
    return w, force


def run_v2_full(ts: TestSet, c: V2Config, cfg: rb.Config, label=""):
    d = v2_signals(ts.m, c)
    state = run_v2(d, c)
    w, force = v2_targets(d, state)
    res, trades = rb.simulate(ts.inst, ts.m.rf_annual, w, ts.start, cfg, force_rebal=force,
                              trade_on_change=False, label=label)
    return d, state, res, trades


def simple_200(ts: TestSet, cfg):
    x = ts.m.qqq_close
    on = x > x.rolling(200).mean()
    w = pd.DataFrame(0.0, index=ts.m.idx, columns=["LEV", "CASH"])
    w.loc[on, "LEV"] = 1.0
    w.loc[~on, "CASH"] = 1.0
    res, _ = rb.simulate(ts.inst, ts.m.rf_annual, w, ts.start, cfg)
    return res, (on != on.shift()).loc[ts.start:].sum() - 1


def v1_no_sqqq(ts: TestSet, cfg):
    c1 = replace(cfg, sqqq_weight=0.0)
    d, reg, res, _ = rb.run_strategy(ts.m, ts.inst, c1, "A", ts.start, "v1")
    r = reg["regime"].loc[ts.start:]
    return res, (r != r.shift()).sum() - 1


def benchmarks(ts: TestSet, cfg):
    out = {}
    idx = ts.m.idx
    names = [(ts.x_name, "QQQ")] if ts.x_name == "QQQ" else [("SPY", "CORE")]
    if ts.core_name != ts.x_name:
        names.append((ts.core_name, "CORE"))
    for nm, key in names:
        w = pd.DataFrame(0.0, index=idx, columns=[key, "CASH"]); w[key] = 1.0
        out[f"B&H {nm}"] = rb.simulate(ts.inst, ts.m.rf_annual, w, ts.start, cfg, drift_band=9.9)[0]["equity"]
    w = pd.DataFrame(0.0, index=idx, columns=["CORE", "LEV", "CASH"]); w[["CORE", "LEV"]] = 0.5
    me = pd.Series(idx.month != np.roll(idx.month, -1), index=idx)
    nm = "50/50 SPMO/TQQQ monthly" if ts.x_name == "QQQ" else "50/50 SPY/3xSPY monthly"
    out[nm] = rb.simulate(ts.inst, ts.m.rf_annual, w, ts.start, cfg, force_rebal=me, drift_band=9.9)[0]["equity"]
    return out


# =============================================================================
# REPORT HELPERS
# =============================================================================
def calmar(eq, m, cfg):
    return rb.metrics(eq, m.rf_annual, cfg)["Calmar"]


def chart_weights(res: pd.DataFrame, title: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.stackplot(res.index, res["LEV"] * 100, res["CORE"] * 100, res["CASH"] * 100,
                 colors=["#2e9e5b", "#8cc7e8", "#f2b134"], labels=["LEV", "CORE", "Cash"], alpha=0.85)
    ax.set_ylim(0, 100); ax.set_ylabel("% of equity"); ax.legend(loc="lower left", ncol=3, fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    return rb.fig_to_b64(fig)


def chart_sens(grids: dict, base: dict) -> str:
    fig, axes = plt.subplots(1, len(grids), figsize=(12, 3.8))
    for ax, (k, g) in zip(axes, grids.items()):
        sc = ax.scatter(g["Max DD"] * 100, g["CAGR"] * 100, c=g["band"] * 100, cmap="viridis", s=22, alpha=0.85)
        b = base[k]
        ax.scatter([b["Max DD"] * 100], [b["CAGR"] * 100], marker="*", s=200, color="#d9534f", zorder=5, label="pre-registered")
        ax.set_title(k, loc="left", fontweight="bold", fontsize=9); ax.set_xlabel("Max DD %"); ax.set_ylabel("CAGR %")
        ax.legend(loc="lower right", fontsize=7)
        fig.colorbar(sc, ax=ax, label="band %")
    fig.tight_layout()
    return rb.fig_to_b64(fig)


def current_v2(d: pd.DataFrame, state: pd.Series, c: V2Config) -> str:
    r = d.iloc[-1]
    cur = state.iloc[-1]
    blk = (state != state.shift()).cumsum()
    since = state.index[blk == blk.iloc[-1]][0].date()
    rows = pd.DataFrame([
        ("QQQ vs 200D (Cash below 0.97×)", f"{r.x:.2f} vs {r.sma200:.2f} (cash line {r.sma200 * (1 - c.band):.2f})",
         f"{(r.x / r.sma200 - 1) * 100:+.1f}%"),
        ("QQQ vs 50D", f"{r.x:.2f} vs {r.sma50:.2f}", f"{(r.x / r.sma50 - 1) * 100:+.1f}%"),
        ("VIX / VIX3M (stress > 1.0)", f"{r.vix:.2f} / {r.vix3m:.2f} = {r.ratio:.3f}", "stress ON" if r.ratio > 1 else "ok"),
        ("20D realized vol → LEV weight if Leveraged", f"{r.sigma20 * 100:.1f}%", f"L = {r.L * 100:.0f}%"),
    ], columns=["Signal", "Value", "Status"])
    streaks = ", ".join(f"{k} {int(rb.streak(d[k])[-1])}" for k in ["trend_up", "trend_break", "lev_ok", "lev_off_slow"])
    return (f"<p class='big'>As of the {d.index[-1].date()} close, v2 is in <b style='color:{rb.REGIME_COLORS[cur]}'>{cur}</b> "
            f"(since {since}).  Consecutive-close streaks: {streaks}.</p>" + rb.html_table(rows))


def validate_upro(ts: TestSet) -> pd.DataFrame:
    real = ts.m.adj_close["UPRO"].dropna().loc["2009-07-01":]
    s = ts.inst["LEV"][0].reindex(real.index)
    rr, rs = real.pct_change().dropna(), s.pct_change().dropna()
    yrs = (real.index[-1] - real.index[0]).days / 365.25
    return pd.DataFrame([{"Ticker": "UPRO vs synthetic 3×SPY", "From": str(real.index[0].date()),
                          "Tracking error (ann.)": (rs - rr).std() * np.sqrt(252), "Correlation": rr.corr(rs),
                          "Real CAGR": (real.iloc[-1] / real.iloc[0]) ** (1 / yrs) - 1,
                          "Synthetic CAGR": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1}])


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    raw = rb.drop_incomplete_today(rb.load_raw())
    tests = build_tests(raw)
    cfg, cfg0 = rb.CFG, replace(rb.CFG, use_tbill=False)
    blocks, crit_rows, grids, bases = [], [], {}, {}
    pct, num = rb.pct, rb.num

    for ts in tests:
        d, state, res, trades = run_v2_full(ts, V2, cfg, f"v2-{ts.key}")
        _, _, res0, _ = run_v2_full(ts, V2, cfg0)
        s200, sw200 = simple_200(ts, cfg)
        v1res, sw1 = v1_no_sqqq(ts, cfg)
        curves = {"v2": res["equity"], "v1 (no SQQQ)": v1res["equity"], "Simple 200D rule (LEV/cash)": s200["equity"]}
        curves.update(benchmarks(ts, cfg))
        stw = state.loc[ts.start:]
        yrs = (res.index[-1] - res.index[0]).days / 365.25
        sw2 = (stw != stw.shift()).sum() - 1
        extra = {
            "v2": {"Switches/yr": f"{sw2 / yrs:.1f}", "Turnover/yr": f"{res['turnover'].sum() / yrs * 100:.0f}%",
                   "Avg LEV wt": f"{res['LEV'].mean() * 100:.0f}%"},
            "v1 (no SQQQ)": {"Switches/yr": f"{sw1 / yrs:.1f}", "Turnover/yr": f"{v1res['turnover'].sum() / yrs * 100:.0f}%",
                             "Avg LEV wt": f"{v1res['TQQQ'].mean() * 100:.0f}%"},
            "Simple 200D rule (LEV/cash)": {"Switches/yr": f"{sw200 / yrs:.1f}",
                                            "Turnover/yr": f"{s200['turnover'].sum() / yrs * 100:.0f}%",
                                            "Avg LEV wt": f"{s200['LEV'].mean() * 100:.0f}%"},
        }
        mt = rb.metrics_table(curves, None, ts.m, cfg, extra)
        mv2 = rb.metrics(res["equity"], ts.m.rf_annual, cfg)
        m0 = rb.metrics(res0["equity"], ts.m.rf_annual, cfg0)
        always = [k for k in curves if k.startswith("50/50")][0]
        c_v2, c_al, c_200 = mv2["Calmar"], calmar(curves[always], ts.m, cfg), calmar(s200["equity"], ts.m, cfg)
        crit = [("Calmar > always-on 50/50", f"{c_v2:.2f} vs {c_al:.2f}", c_v2 > c_al),
                ("Max DD no worse than −40%", pct(mv2["Max DD"]), mv2["Max DD"] >= -0.40),
                ("< 4 switches / yr", f"{sw2 / yrs:.1f}", sw2 / yrs < 4),
                ("Calmar > simple 200D rule", f"{c_v2:.2f} vs {c_200:.2f}", c_v2 > c_200)]
        for name, val, ok in crit:
            crit_rows.append({"Test set": ts.title, "Criterion": name, "Value": val, "Pass": "✅" if ok else "❌"})
        # crisis windows
        crows = []
        for cname, a, b in rb.CRISES + [("1998 LTCM / Asia", "1998-07-17", "1998-10-08")]:
            if pd.Timestamp(a) < pd.Timestamp(ts.start) or pd.Timestamp(a) > ts.m.idx[-1]:
                continue
            row = {"Window": f"{cname}<br><span class='small'>{a} → {b}</span>"}
            for k, s in curves.items():
                ret, mdd = rb.window_stats(s, a, b)
                row[k] = f"{pct(ret)}<br><span class='small'>DD {pct(mdd)}</span>"
            crows.append(row)
        share = stw.value_counts(normalize=True).reindex(STATES).fillna(0)
        dplot = d.loc[ts.start:].rename(columns={"x": "qqq"})
        blocks.append(f"""
<h2>{ts.title}</h2>
<img src='data:image/png;base64,{rb.chart_equity(curves, f"Equity, {ts.title}")}'>
<img src='data:image/png;base64,{rb.chart_regimes(dplot, stw, f"{ts.x_name} shaded by v2 state", STATES, ts.x_name)}'>
<img src='data:image/png;base64,{chart_weights(res, "v2 allocation over time")}'>
<p>Time in state: {" · ".join(f"<b style='color:{rb.REGIME_COLORS[k]}'>{k}</b> {v * 100:.0f}%" for k, v in share.items())}.
v2 with 0% cash: CAGR {pct(m0["CAGR"])}, max DD {pct(m0["Max DD"])}.</p>
<h3>Metrics (cash earns T-bills)</h3>{rb.html_table(mt, {c: pct for c in ["CAGR", "Max DD", "Vol"]})}
<h3>Crisis windows (return, and max drawdown inside the window)</h3>{rb.html_table(pd.DataFrame(crows))}
<h3>Taxable-account diagnostics (v2)</h3>{rb.html_table(pd.DataFrame([{**rb.tax_stats(res.rename(columns={"CORE": "SPMO", "LEV": "TQQQ"}).assign(SQQQ=0.0), {"SPMO": ts.inst["CORE"], "TQQQ": ts.inst["LEV"], "SQQQ": ts.inst["LEV"]})}]))}
""")
        # CSVs
        out = d.loc[ts.start:, ["x", "sma50", "sma200", "vix", "vix3m", "ratio", "sigma20", "L",
                                "trend_up", "trend_break", "lev_ok", "stress", "lev_off_slow"]].copy()
        out["state"] = stw
        for c in ["CORE", "LEV", "CASH"]:
            out[f"w_{c}"] = res[c].round(4)
        out["equity"] = res["equity"].round(6)
        out.round(4).to_csv(os.path.join(OUT, f"daily_states_v2_{ts.key}.csv"), index_label="date")
        trades.to_csv(os.path.join(OUT, f"trades_v2_{ts.key}.csv"), index=False)
        print(f"\n== {ts.key}")
        for k, s in curves.items():
            mm = rb.metrics(s, ts.m.rf_annual, cfg)
            print(f"  {k:32s} CAGR {mm['CAGR'] * 100:6.1f}%  MDD {mm['Max DD'] * 100:6.1f}%  Sharpe {mm['Sharpe']:.2f}  Calmar {mm['Calmar']:.2f}")
        print(f"  v2 switches/yr {sw2 / yrs:.1f}  v1 {sw1 / yrs:.1f}  200D {sw200 / yrs:.1f}")
        if not args.no_sensitivity:
            g = []
            for combo in itertools.product(*SENS.values()):
                c2 = replace(V2, **dict(zip(SENS.keys(), combo)))
                _, st2, r2, _ = run_v2_full(ts, c2, cfg)
                mm = rb.metrics(r2["equity"], ts.m.rf_annual, cfg)
                s2 = st2.loc[ts.start:]
                g.append({**dict(zip(SENS.keys(), combo)), "CAGR": mm["CAGR"], "Max DD": mm["Max DD"],
                          "Calmar": mm["Calmar"], "Switches/yr": ((s2 != s2.shift()).sum() - 1) / yrs})
            g = pd.DataFrame(g)
            g.to_csv(os.path.join(OUT, f"sensitivity_v2_{ts.key}.csv"), index=False)
            grids[ts.key] = g
            bases[ts.key] = {**mv2, "Calmar_always": c_al, "Calmar_200": c_200}
        if ts.key == "qqq_real":
            current_html = current_v2(d, state, V2)
        if ts.key == "spx_oos":
            upro = validate_upro(ts)

    crit = pd.DataFrame(crit_rows)
    crit.to_csv(os.path.join(OUT, "criteria_v2.csv"), index=False)
    sens_html = "<p>Skipped.</p>"
    if grids:
        rows = []
        for k, g in grids.items():
            b = bases[k]
            rows.append({"Test set": k, "CAGR range": f"{pct(g['CAGR'].min())} – {pct(g['CAGR'].max())}",
                         "Median CAGR": pct(g["CAGR"].median()),
                         "Max DD range": f"{pct(g['Max DD'].min())} – {pct(g['Max DD'].max())}",
                         "Combos with Calmar > always-on": f"{(g['Calmar'] > b['Calmar_always']).sum()}/81",
                         "Combos with Calmar > 200D rule": f"{(g['Calmar'] > b['Calmar_200']).sum()}/81",
                         "Combos with DD ≥ −40%": f"{(g['Max DD'] >= -0.40).sum()}/81",
                         "Switches/yr range": f"{g['Switches/yr'].min():.1f} – {g['Switches/yr'].max():.1f}"})
        oat = []
        for k, g in grids.items():
            for p in SENS:
                med = g.groupby(p)[["CAGR", "Max DD"]].median()
                for v, r in med.iterrows():
                    oat.append({"Test set": k, "Param": p, "Value": v, "Median CAGR": r["CAGR"], "Median max DD": r["Max DD"]})
        sens_html = (f"<img src='data:image/png;base64,{chart_sens(grids, bases)}'>"
                     + rb.html_table(pd.DataFrame(rows))
                     + "<details><summary>Median result by parameter value (other three varied)</summary>"
                     + rb.html_table(pd.DataFrame(oat), {"Median CAGR": pct, "Median max DD": pct}) + "</details>")

    verdict_path = os.path.join(rb.HERE, "v2_verdict.html")
    verdict = open(verdict_path).read() if os.path.exists(verdict_path) else "<p>(verdict pending)</p>"
    spec = open(os.path.join(rb.HERE, "V2_SPEC.md")).read()
    vfmt = {"Tracking error (ann.)": pct, "Real CAGR": pct, "Synthetic CAGR": pct, "Correlation": lambda x: num(x, 4)}
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>QQQ regime strategy v2 backtest</title>
<meta name='claude:search' content='Backtest report for version 2 of a three-state leveraged ETF rotation strategy (leveraged, unleveraged, cash) driven by a 200-day trend filter, VIX term structure and volatility scaling. It compares pre-registered rules against version 1, a simple 200-day rule and buy-and-hold on QQQ and an out-of-sample S&amp;P 500 test, with equity curves, pass/fail criteria, crisis windows and sensitivity.'>
<meta name='viewport' content='width=device-width,initial-scale=1'><style>{rb.CSS}</style></head><body>
<h1>Regime strategy v2: Leveraged / Unleveraged / Cash</h1>
<p class='sub'>Through the {tests[0].m.idx[-1].date()} close. The rules were pre-registered in <code>V2_SPEC.md</code> (commit 000e72d) before any v2 run. Research for Evan to judge, not advice.</p>
<div class='verdict'>{verdict}</div>
<h2>Pre-registered success criteria</h2>{rb.html_table(crit)}
{''.join(blocks[::-1])}
<h2>Sensitivity (stability check, not optimisation): 81 combos per test set</h2>{sens_html}
<h2>Current state (QQQ, real ETFs)</h2>{current_html}
<h2>Data check: synthetic 3× SPY vs real UPRO</h2>{rb.html_table(upro, vfmt)}
<h2>The pre-registered spec</h2><pre style='white-space:pre-wrap;font-size:12px;background:#f6f8fb;padding:12px;border-radius:6px'>{spec.replace('<', '&lt;')}</pre>
</body></html>"""
    with open(os.path.join(OUT, "regime_v2_report.html"), "w") as f:
        f.write(html)
    print(crit.to_string())
    for k, g in grids.items():
        b = bases[k]
        print(k, "CAGR", g.CAGR.min().round(3), g.CAGR.median().round(3), g.CAGR.max().round(3),
              "DD", g["Max DD"].min().round(3), g["Max DD"].max().round(3),
              "beat always", (g.Calmar > b["Calmar_always"]).sum(), "beat200", (g.Calmar > b["Calmar_200"]).sum(),
              "dd ok", (g["Max DD"] >= -0.4).sum(), "sw", g["Switches/yr"].min().round(1), g["Switches/yr"].max().round(1))
    print(upro.to_string())
    print("Report:", os.path.join(OUT, "regime_v2_report.html"))


if __name__ == "__main__":
    main()

from __future__ import annotations

from tabulate import tabulate

from .options import OptionPick
from .screener import ScreenResult


def format_screen_table(results: list[ScreenResult], limit: int = 20) -> str:
    rows = []
    for r in results[:limit]:
        rows.append([
            r.ticker,
            "PASS" if r.trend_ok else "-",
            r.rs_rating if r.rs_rating is not None else "-",
            r.metrics.get("price", "-"),
            r.metrics.get("pct_above_52w_low", "-"),
            r.metrics.get("pct_below_52w_high", "-"),
        ])
    headers = ["Ticker", "Trend Template", "RS Rating", "Price", "% Above 52w Low", "% Below 52w High"]
    return tabulate(rows, headers=headers)


def format_pick_report(candidate: ScreenResult, option: OptionPick) -> str:
    lines = []
    lines.append(f"Top Trend Template + strongest-RS candidate: {candidate.ticker}")
    lines.append(f"  RS Rating: {candidate.rs_rating}")
    for k, v in candidate.metrics.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    if not option.ok:
        lines.append(f"Option selection failed: {option.reason}")
        return "\n".join(lines)

    c = option.contract
    lines.append("Selected option contract:")
    lines.append(f"  {candidate.ticker} {c['expiration']} {c['strike']}C")
    lines.append(f"  Bid/Ask: {c['bid']} / {c['ask']}  (mid {c['mid']}, spread {c['spread_pct']}%)")
    lines.append(f"  Delta: {c['delta']}")
    lines.append(f"  IV: {c['iv_pct']}%  IV Rank (vs trailing realized vol): {c.get('iv_rank')}")
    lines.append(f"  Open Interest: {c['open_interest']}  Volume: {c['volume']}")
    if option.reason:
        lines.append(f"  Note: {option.reason}")
    return "\n".join(lines)

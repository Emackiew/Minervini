#!/usr/bin/env python3
"""Minervini Trend Template screener + Robinhood option selector.

Screens the NASDAQ-100 universe (via yfinance) for Mark Minervini's 8-point
Trend Template, ranks qualifiers by IBD-style Relative Strength, and for the
strongest-RS qualifier selects a liquid, IV-gated call option (via
Robinhood) suited to a high-conviction directional swing trade.

Usage:
    python main.py                      # full screen + option pick
    python main.py --no-options         # screen only, skip Robinhood step
    python main.py --tickers AAPL,NVDA  # screen a custom ticker list
    python main.py --min-rs 80          # raise the RS Rating bar

Requires ROBINHOOD_USERNAME / ROBINHOOD_PASSWORD (and optionally
ROBINHOOD_MFA_CODE) in the environment unless --no-options is passed.
"""
from __future__ import annotations

import argparse
import sys

from minervini.options import rh_login, select_option
from minervini.report import format_pick_report, format_screen_table
from minervini.screener import MIN_RS_RATING, screen_universe, top_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", help="Comma-separated ticker override instead of the full NASDAQ-100 universe")
    parser.add_argument("--min-rs", type=int, default=MIN_RS_RATING, help=f"Minimum RS Rating to qualify (default {MIN_RS_RATING})")
    parser.add_argument("--no-options", action="store_true", help="Skip the Robinhood option-selection step")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-ticker fetch progress output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",")] if args.tickers else None

    results = screen_universe(tickers=tickers, min_rs_rating=args.min_rs, progress=not args.quiet)

    print("\n=== Screen results (top 20 by RS Rating) ===")
    print(format_screen_table(results))

    candidate = top_candidate(results)
    if candidate is None:
        print("\nNo NASDAQ-100 constituent currently clears the Trend Template "
              f"with RS Rating >= {args.min_rs}.")
        return 0

    print("\n=== Strongest RS qualifier ===")
    if args.no_options:
        print(f"{candidate.ticker} (RS {candidate.rs_rating}) -- option selection skipped (--no-options)")
        return 0

    rh_login()
    option = select_option(candidate.ticker)
    print(format_pick_report(candidate, option))
    return 0


if __name__ == "__main__":
    sys.exit(main())

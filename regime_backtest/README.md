# QQQ 4-regime rotation backtest (SPMO / TQQQ / cash / SQQQ)

Research backtest. Not advice, and it places no orders.

```bash
pip install -r ../requirements.txt
python regime_backtest.py            # uses data_cache.pkl if present, else downloads from Yahoo
python regime_backtest.py --refresh  # force a fresh download
python regime_backtest.py --no-sensitivity   # skip the 81-combo grid (~10 s instead of ~40 s)
```

All parameters live in the `Config` dataclass at the top of `regime_backtest.py`.

| File | What |
|---|---|
| `output/regime_backtest_report.html` | Self-contained report: verdict, then charts, metrics, SQQQ scorecard, crisis table, sensitivity, current state, data checks, assumptions |
| `output/daily_regimes.csv` | Real-ETF period: signals, conditions, regime, SQQQ flags, weights and equity for exit variants A and B |
| `output/daily_regimes_extended.csv` | Same for the 2000+ synthetic run |
| `output/trades.csv` / `trades_extended.csv` | Every execution (date, ticker, side, % of equity, fill price, reason) |
| `output/sqqq_trades.csv` | SQQQ sleeve round trips for every run |
| `output/sensitivity_grid_*.csv` | All 81 parameter combinations |
| `verdict.html`, `assumptions.html` | Hand-written text pulled into the report |
| `robinhood_spotcheck.json` | Closes pulled with read-only Robinhood MCP calls, used for the cross-check |

## v2 (Leveraged / Unleveraged / Cash, no SQQQ)

The rules were pre-registered in `V2_SPEC.md` (commit 000e72d) before any v2 run.

```bash
python regime_v2.py                  # QQQ real, QQQ extended, S&P 500 out-of-sample + 81-combo sensitivity (~30 s)
```

Outputs are in `output/v2/`:
- `regime_v2_report.html`
- `criteria_v2.csv` (pass/fail against the pre-registered criteria)
- `daily_states_v2_*.csv`
- `trades_v2_*.csv`
- `sensitivity_v2_*.csv`

The hand-written verdict is in `v2_verdict.html`.

## TQQQ 200D trend + ATR trailing exit

The rules were pre-registered in `TQQQ_TREND_SPEC.md` (commit f16b01b).

```bash
python tqqq_trend.py      # real TQQQ 2010+, synthetic 3x Nasdaq-100 1985+, 24-combo sensitivity, bootstrap (~10 s)
```

Outputs are in `output/tqqq_trend/`:
- `tqqq_trend_report.html`
- `trades_*.csv`
- `daily_real.csv`
- `sensitivity_*.csv`

The hand-written verdict is in `tqqq_trend_verdict.html`.

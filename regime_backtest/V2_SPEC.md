# v2 regime rules: written down BEFORE any v2 backtest was run

The rules and parameters below are fixed. The success criteria are set in advance. The sensitivity runs only check stability and never change the parameters below. Anything changed after seeing results must be marked as a new version (v3), never as a fix to v2.

## Why v2 (what v1 showed)
- QQQ did better while v1 was in cash than while it was in Risk-on. Its fast exits (3 closes below the 50D, or 8% off the high) sold near short-term lows: 31 of 39 Correction episodes since 2015 ended with QQQ higher than where v1 went to cash.
- The SQQQ sleeve fired 11 times in 26 years and added nothing. It is **dropped**, and Crash merges into Cash.
- The VIX < 20 cap kept v1 out of leverage for the whole 2020–21 rally.
- The 3-close confirmation left v1 in 50% TQQQ for the first leg of the Feb 2020 crash.
- About 9 switches a year and 466% turnover, all of it short-term.

## Instruments
- **CORE**: SPMO for the QQQ test (SPY before Oct 2015 on the extended run), SPY for the S&P 500 test.
- **LEV**: TQQQ for the QQQ test (synthetic before 2010 on the extended run), synthetic 3× SPY for the S&P 500 test: `3·r − (0.91% + 2·T-bill)/252`.
- **CASH**: T-bills (^IRX). A 0%-cash version is also reported.
- Signal index **X**: QQQ for the QQQ test, SPY for the S&P 500 test. Signals use X's split-adjusted close, plus VIX and VIX3M.

## States and allocations
| State | Allocation |
|---|---|
| Leveraged | CORE 50% + LEV `L`, plus the remainder `0.5 − L` in CORE. `L = 0.5 × min(1, 20% / σ20)`, rounded down to the nearest 5%. σ20 is the annualized std. dev. of X's daily log returns over the last 20 closes. |
| Unleveraged | 100% CORE |
| Cash | 100% T-bills |

## Signals (all at day t's close, using data up to t only)
- `trend_up`: X > 200D SMA
- `trend_break`: X < 0.97 × 200D SMA (3% hysteresis band below the line)
- `lev_ok`: X > 200D SMA **and** X > 50D SMA **and** VIX/VIX3M < 1.0. The VIX test is skipped before VIX3M data exists in 2006.
- `stress`: VIX/VIX3M > 1.0 (never true before 2006)
- `lev_off_slow`: X < 50D SMA

## Transitions
| From → To | Condition | Confirmation | Min hold in current state |
|---|---|---|---|
| any → Cash | `trend_break` | 3 consecutive closes | none |
| Leveraged → Unleveraged | `stress` | **1 close (immediate)** | none |
| Leveraged → Unleveraged | `lev_off_slow` | 3 consecutive closes | none |
| Cash → Unleveraged | `trend_up` | 3 consecutive closes | 10 trading days |
| Unleveraged → Leveraged | `lev_ok` | 3 consecutive closes | 10 trading days |

- Cash never goes straight to Leveraged.
- If no condition fires, the state stays the same. Moves toward defense win ties.
- **Starting state** (first day all indicators exist): Leveraged if `lev_ok`, else Unleveraged if `trend_up`, else Cash.

## Execution (same as v1)
- A signal at day t's close trades at day t+1's adjusted open.
- 5 bps slippage per side.
- A state change always rebalances.
- Within a state, rebalance only when a holding is more than 5pp from target. Moving the vol-scaled target alone does not force a trade.

## Test sets
1. **QQQ, real ETFs**, 2015-10-14 → latest. In sample: this data was seen while diagnosing v1.
2. **QQQ, extended**, 2000 → latest (synthetic TQQQ, SPY as the SPMO proxy). In sample.
3. **S&P 500 out-of-sample**, 1994 → latest. X = SPY, CORE = SPY, LEV = synthetic 3× SPY. This was never looked at during design. It is the main test.

## Comparisons
- Buy-and-hold X; buy-and-hold CORE; 50/50 CORE/LEV rebalanced monthly ("always-on").
- **Simple 200D rule**: 100% LEV when X > 200D SMA at the close, else 100% cash. No band and no confirmation.
- **v1 without SQQQ** (Crash = 100% cash), using the same signal index X.

## Success criteria (fixed in advance; judged mainly on test 3, and reported for all three)
1. Calmar (CAGR ÷ |max DD|) above the always-on 50/50.
2. Max drawdown no worse than −40%.
3. Fewer than 4 state switches per year.
4. Calmar above the simple 200D rule. **If v2 fails this, the simple rule wins and v2's extra complexity is not worth it.**

## Sensitivity (stability only, never used to pick values)
- Band: 0 / 3 / 5%.
- Vol target: 15 / 20 / 25%.
- Confirmation: 2 / 3 / 5 closes.
- Min hold: 5 / 10 / 20 days.

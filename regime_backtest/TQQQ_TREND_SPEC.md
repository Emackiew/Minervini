# TQQQ 200D trend + ATR trailing exit: rules fixed BEFORE the first run

What was asked: "buy TQQQ when it rises above the 200D MA, close when price falls below, and use an ATR trailing close on really profitable runs."

The request leaves some details open. Each choice below was made before seeing any results and is marked **(choice)**. The sensitivity grid checks stability only; it is never used to pick values.

## Core rules (primary configuration)
- **Signal price**: TQQQ's own split-adjusted daily close, compared with **TQQQ's own 200-day SMA**, because the request says "it". For comparison only, the same trades are also run with QQQ's close versus QQQ's 200D.
- **Entry**: when flat and the close is above the 200D SMA, buy 100% TQQQ at the next fill. **(choice)** If TQQQ is already above its 200D on the first test day, the strategy starts in the position.
- **Trend exit**: a close below the 200D SMA sells 100% at the next fill.
- **"Really profitable run" (choice)**: the trailing stop arms once the highest close since entry is **≥ +50%** above the entry fill price.
- **ATR trailing stop (choice)**: chandelier stop = highest close since entry − **3 × ATR(14)**, using Wilder smoothing and true range from high/low/close. Once armed, a close below the stop sells at the next fill. The stop is checked on closes only, because there's no intraday data.
- **Re-entry after an ATR exit (choice)**: buy again when the close is above the 200D **and** above the highest close of the previous 20 days (a breakout that shows the trend has resumed). After a 200D exit, the normal entry rule applies.
- **Cash** earns the prior day's 3-month T-bill (^IRX). A 0% cash version is also reported.
- **Costs**: 5 bps slippage per side.

## Fills
- **Real TQQQ (2010 →)**: a signal at day t's close fills at day t+1's open. A next-close fill is also reported, to show how much the fill assumption matters.
- **Synthetic long history (1985 →)**: fills at day t+1's **close**. The Nasdaq-100 index has no real opening prices before 1999.

## Test periods
1. **Real TQQQ**: first day with a 200D value (late 2010) → latest close.
2. **Synthetic TQQQ, 1985 → latest.** Daily return = `3 × r − (0.86% + 2 × T-bill)/252`. The underlying is the ^NDX price index before 1999-03-10 (no dividends) and QQQ adjusted closes after. Synthetic high and low come from 3× the underlying's high and low relative to the prior close. Results are reported separately for 1986–1999, 2000–2009 and 2010 → latest, in addition to the full run.

## Comparisons
- Pure 200D rule on TQQQ (the same rule with no ATR stop). This is the key comparison: does the ATR layer add anything?
- TQQQ traded on the QQQ 200D signal.
- Buy-and-hold TQQQ.
- Buy-and-hold QQQ.

## How the ATR layer is judged (fixed in advance)
The ATR layer "helps" only if, against the pure 200D rule, it improves Calmar in at least 3 of the 4 test windows (real 2010 →, synthetic 1986–99, 2000–09, 2010 →) **and** in most of the sensitivity grid. Otherwise it is cosmetic.

## Sensitivity (stability only)
- Activation: +25 / +50 / +100%.
- ATR multiple: 2 / 3 / 4 / 5.
- Re-entry: 20-day breakout / fresh 200D cross only.

That is 24 combinations, run on real TQQQ and on the synthetic 1985 → series.

## Robustness extras
- A block bootstrap (60-day blocks) of the strategy's daily returns gives the spread of 10-year outcomes (CAGR and max drawdown).
- Worst single-day losses.
- Taxable-account diagnostics: share of holds under 1 year, and loss exits re-bought within 30 days.

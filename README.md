# Minervini Trend Template Screener + Option Selector

Screens the NASDAQ-100 for Mark Minervini's 8-point Trend Template
("Trade Like a Stock Market Wizard" / SEPA methodology), ranks qualifiers
by IBD-style Relative Strength, and picks a liquid, IV-gated call option
on the strongest-RS qualifier via a Robinhood connection.

## Methodology

### Trend Template (8 criteria, price data via `yfinance`)

1. Price > 150-day SMA and > 200-day SMA
2. 150-day SMA > 200-day SMA
3. 200-day SMA has been trending up for at least 1 month
4. 50-day SMA > 150-day SMA and > 200-day SMA
5. Price > 50-day SMA
6. Price is at least 25% above its 52-week low
7. Price is within 25% of its 52-week high
8. RS Rating >= 70 (80-90+ treated as high conviction)

A ticker only qualifies if all eight criteria pass.

### Relative Strength (RS) Rating

Approximates IBD's RS Rating: a raw score weights the most recent
quarter's return most heavily (40%), blended with the prior three
quarters (20% each), then converts to a 1-99 percentile rank against the
NASDAQ-100 universe being screened.

### Option selection (via Robinhood)

For the qualifying ticker with the highest RS Rating:

- Picks an expiration 45-120 days out (target ~75 DTE).
- Filters strikes to liquid contracts: open interest >= 500, volume >= 50,
  bid/ask spread <= 10% of mid.
- Applies an **IV Rank gate**: since Robinhood doesn't expose historical
  IV, IV Rank is approximated against the underlying's own trailing
  21-day annualized realized volatility (1yr, from `yfinance`) — skipping
  strikes priced too cheap (no vol edge) or too rich (crush risk) relative
  to that stock's own recent vol regime. Default band: 20-65 percentile.
- Among strikes that clear both filters, selects the one closest to a
  0.70 delta call — directional exposure with less theta/IV drag than an
  OTM lotto strike.

## Setup

```bash
pip install -r requirements.txt
export ROBINHOOD_USERNAME=you@example.com
export ROBINHOOD_PASSWORD=your-password
export ROBINHOOD_MFA_CODE=123456   # only if your account uses app-based 2FA
```

## Usage

```bash
python main.py                      # full screen + option pick
python main.py --no-options         # screen only, skip Robinhood
python main.py --tickers AAPL,NVDA  # screen a custom ticker list
python main.py --min-rs 80          # raise the RS Rating bar
```

## Disclaimer

This is a research/screening tool, not investment advice. Options
involve risk and are not suitable for all investors. Verify all data
(price, greeks, liquidity) directly in your brokerage before trading.

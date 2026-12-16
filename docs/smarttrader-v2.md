# SmartTrader v2 (paper)

V2 runs beside the frozen v1 holdout. V1 config/code behaviour is untouched
and remains the default. Enable v2 on the NAS with:

    SMARTTRADER_CONFIG_DIR=config/v2

then restart/redeploy. Unset it to return to v1. Live trading is NOT enabled
by this switch; the existing arming gate (ENABLE_LIVE_TRADING +
LIVE_ACCOUNT_ALLOWLIST) still applies and stays off.

## Honest maths

Remi accepts 5% drawdown and wants 10% income (return/DD = 2). Current
evidence does not support that: v1 OOS CAGR is 1.93% at 2.17% max drawdown
(return/DD ~0.9, and pre-freeze expectancy is selection-biased upward).
V2 scales effective risk 2.12x (summed effective risk 1.771% -> 3.75%),
which targets ~4.7% modelled max drawdown and ~4-4.5% CAGR **if the edge
holds**. That uses the 5% DD budget sensibly; it does not manufacture 10%.
Closing the gap to 10% requires a better edge (more/better strategies,
diversification per issue #15), not more leverage on this one.

## V2 risk numbers

- Halt at 5% drawdown, de-risk from 3.5%, daily pause 1.5%, weekly 3.0%
- Per-trade cap 1.0% (gold capped 0.70%), min 0.05%, open-risk cap 4.0%
- Evidence-scaled full risk: AUD_USD 0.45, NZD_USD 0.40, USD_JPY 0.45,
  XAU_USD 0.70, AAPL 0.95, MSFT 0.90, NVDA 1.00
- Probation (AUD, NZD, USD_JPY, MSFT) enforced at 0.5x in LiveEngineV2;
  effective risks 0.225 / 0.20 / 0.225 / 0.45. Effective sum 3.75%.
- Correlation caps by summed risk (RiskGovernorV2): any currency direction
  <= 1.75%, combined USD-leg + US-equity gross <= 3.0%
- Strict validation (config_v2.validate_v2): duplicate symbols, unknown
  keys, single-strategy caps, halt > de-risk, gate failures must be on
  probation or startup fails closed.

## Holdout

V2 manifest: config/v2/holdout_manifest.json, judge from 2026-12-16.
Judge v2 only on forward paper data. Run v1 and v2 on separate paper
accounts/state dirs if running both; do not tune v2 on v1 holdout results.

## Dynamic universe

V2 is not a fixed symbol list. `config/v2/strategy_space.yaml` holds a broad
candidate universe of 92 instruments (expanded 2026-12-16 at Remi's request
for more pairs/utilities/whatever; only liquid instruments the existing
brokers route — FX/metals via OANDA, stocks/ETFs/crypto via Alpaca):

- **22 FX**: 7 majors, crosses (EUR_GBP/JPY/AUD/CHF/CAD, GBP_JPY/AUD/CAD,
  AUD_JPY/CAD/NZD, NZD_JPY, CAD_JPY) and USD_SGD, USD_SEK.
- **2 metals**: XAU_USD, XAG_USD (OANDA spot; no platinum/palladium —
  not reliably routed/priced in this stack).
- **8 crypto**: BTC, ETH, SOL, XRP, DOGE, LINK, AVAX, LTC (Alpaca spot,
  long only).
- **60 stocks/ETFs**: index ETFs (SPY, QQQ, IWM, DIA, EEM, EFA), rates
  (TLT, IEF), sector ETFs (XLE, XLF, XLK, XLV, XLU utilities, XLI, XLP,
  XLY), commodity ETFs (GLD, SLV, USO, UNG, DBA) and 39 liquid large-caps
  across sectors, incl. utilities NEE, DUK, SO.

ETFs deliberately overlap constituents (SPY/QQQ/sector ETFs vs mega-caps,
GLD/SLV vs XAU/XAG, TLT vs USD): the scanner may pick either expression of
a view, while top-8 selection plus correlation/open-risk caps bound the
combined exposure. Deliberately excluded: exotic FX (wide spreads),
OANDA index/commodity CFDs (code routes only forex/metals to OANDA;
index/commodity exposure comes via ETFs instead), leveraged/inverse ETFs,
small-caps, options/futures, and BRK.B (broker/Yahoo symbol mismatch).
Liquidity is ranked as a percentile within each asset class so raw
dollar-volume cannot turn the scanner into a stocks-only picker.
`scripts/scan_universe.py` runs the daily review: trend (EMA50/200 +
momentum), volatility quality (ATR sweet spot), liquidity proxy (dollar
volume), plus an optional news-sentiment tilt via a pluggable provider
(default off, weight hard-capped at 15% — news tilts selection, it never
triggers entries; no paid APIs, no paywall scraping).

Selection is top 8 with hysteresis: incumbents get +0.05 score bonus and at
most 2 swaps/day, so the universe rotates slowly. Newly selected symbols
trade template Donchian params on probation (half risk) until forward
evidence exists; correlation/open-risk caps bind regardless. Every scan
appends its rationale to `data/universe_selection.jsonl`. Dry-run by
default; `--apply` rewrites the v2 live config (backup kept) and starts a
new judge-from period for the rotated set. Suggested NAS cron: daily
before market open, dry-run first week, then --apply.

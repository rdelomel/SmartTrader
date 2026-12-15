# Strategy governance (issues #8, #15)

## Holdout freeze

`config/risk_limits.yaml: holdout` holds `frozen_at` / `judge_from` (ISO
dates, null until a human freezes the live set). Once set, the frozen config
in `config/live_strategy.yaml` is judged **only** on data after `judge_from`
(forward paper trading counts). Do not re-select parameters on holdout data;
that turns it back into training data. Acceptance gates now require
≥50 OOS trades, expectancy ≥0.10R after costs and ≥70% profitable folds.

## Take-profit parity

`per_trade.take_profit_r` in `config/risk_limits.yaml` is the single source
for backtest, walk-forward and live. It is currently `0.0` (no fixed TP),
matching the evidence the live strategies were selected on. Changing it
invalidates existing OOS stats until walk-forward is re-run; test 0 / 3R / 4R
in walk-forward before choosing a cap.

## Diversification (config-ready, not yet enabled)

The live book (AUD_USD, NZD_USD, USD_JPY, XAU_USD 4h + AAPL, MSFT, NVDA 1d)
is concentrated: three USD-correlated FX pairs plus gold plus three
correlated mega-cap tech names. No new sleeves were enabled in the
2026-12-16 fix pass because there is no out-of-sample evidence for them yet.
The search universe in `config/strategy_space.yaml` already contains index
proxies (SPY, QQQ) and additional FX/metals; genuinely uncorrelated sleeves
(index trend, rates/commodity trend via available instruments) should enter
only through the same walk-forward gates + holdout, sized by realised
volatility/correlation rather than OOS Sharpe alone. Single-stock backtests
on today's winners carry survivorship bias; prefer SPY/QQQ or a
point-in-time universe for research claims. RSI reversion expectancy
(~0.065R in the pruned live file) is below the new 0.10R gate and should be
dropped or given a stronger regime filter at the next config generation,
decided on holdout data.

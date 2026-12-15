# Holdout protocol (issue #8)

Frozen **2026-12-16**. The live strategy set in `config/live_strategy.yaml`
(7 strategies: AUD_USD, NZD_USD, USD_JPY, XAU_USD 4h + AAPL, MSFT, NVDA 1d)
is judged **only** on forward data from `judge_from: 2026-12-16` onward.
Forward paper trading counts; backtests over pre-freeze data do not.

## The freeze

- `config/holdout_manifest.json` pins SHA256 hashes of
  `config/live_strategy.yaml`, `config/risk_limits.yaml` and the strategy /
  engine / governor / cost code, plus the git SHA and the frozen strategy
  list with parameters.
- `config/risk_limits.yaml: holdout` carries `frozen_at` / `judge_from`.
- Verify any time: `python3 scripts/freeze_holdout.py --verify`.
  Drift means the config being traded is no longer the config being judged —
  either revert the change or declare a new freeze (new date, new manifest,
  holdout clock restarts). Never quietly update the manifest to match a
  changed config and keep the old judge_from.

## Why

The frozen set survived a search over ~5,760 configurations plus manual
pruning to the highest PF/WR names on the same out-of-sample data used to
judge them. Pre-freeze expectancy (0.063–0.14R) is therefore upward-biased
and within noise. The holdout is the first unbiased evidence.

## Contamination — what voids the holdout

- Changing symbols, parameters, risk %, take-profit, stops or entry/exit
  rules because of anything observed after 2026-12-16.
- Re-running walk-forward / config manager with post-freeze data and applying
  the result (`scripts/research.py --apply`) before a verdict.
- Dropping a losing strategy mid-holdout, or adding a winner, based on
  holdout performance. (Risk-governor halts and bug fixes that do not change
  signal logic are fine; log them.)
- Judging on a window chosen after seeing results (start/end cherry-picking).

Bug fixes that change fills/exits (e.g. execution changes) do not void the
freeze but must be noted in the weekly check, since they change realised
costs versus the frozen assumptions.

## Minimum sample before judging

All of: **≥50 closed trades**, **≥3 calendar months** with trades, and
expectancy measured in R. Until then the verdict is **INSUFFICIENT DATA** —
no keep/kill/scale decision, no parameter changes. At the current trade rate
expect this to take weeks to a few months; that is the point.

## Gates (once sample is sufficient)

- Expectancy ≥ **0.10R** after costs
- ≥ **70%** profitable months
- Profit factor, win rate, max drawdown and Sharpe reported alongside
- Return vs **cash (0%)** and vs **SPY buy-and-hold** over the same window

## Decision rules

- **PASS** (all gates): keep trading paper; scaling risk up requires a
  separate decision and at most the existing per-update risk cap. Live
  arming still needs its own explicit gate (issue #12).
- **FAIL**: kill or return the set to research. Any successor set gets a new
  freeze and a new holdout; do not tune on the failed holdout and re-judge
  on the same data.
- **INSUFFICIENT DATA**: keep collecting. Do not peek-and-tweak.

## Weekly check cadence

Once a week (same weekday, ~10 minutes):

```bash
python3 scripts/freeze_holdout.py --verify
python3 scripts/holdout_report.py \
  --events data/live_engine_events.jsonl \
  --equity data/equity_curve.jsonl --fetch-spy
```

Record trades count, expectancy R, PF, drawdown, verdict, and any engine
changes/bugs that week. Looking weekly is fine; acting on weekly noise is
contamination.

#!/usr/bin/env python3
"""Holdout evaluation report (issue #8): judge the frozen config only on
forward data from judge_from onward, vs cash and SPY buy-and-hold.

Inputs (any combination):
  --events data/live_engine_events.jsonl   entry/exit pairs -> closed trades
  --trades trades.csv|trades.json          date,pnl,r columns (r optional)
  --equity data/equity_curve.jsonl|equity.csv
  --benchmark-csv spy.csv                  date,close (or date,return)
  --fetch-spy                              load SPY via HistoryProvider cache/Yahoo

Usage: python3 scripts/holdout_report.py --events data/live_engine_events.jsonl \
           --equity data/equity_curve.jsonl --fetch-spy [--json]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd  # noqa: E402

from src.core.data import benchmark_daily_returns  # noqa: E402
from src.core.holdout import (MANIFEST_PATH, equity_series, evaluate_holdout,  # noqa: E402
                              format_holdout, load_manifest, load_rows,
                              normalize_trades, trades_from_events, verify_manifest)


def _benchmark(args):
    if args.benchmark_csv:
        rows = load_rows(args.benchmark_csv)
        if rows and 'return' in rows[0]:
            return pd.Series({pd.to_datetime(r['date']): float(r['return']) for r in rows}).sort_index()
        closes = equity_series([{'date': r.get('date'), 'equity': r.get('close')} for r in rows])
        return closes.pct_change().dropna()
    if args.fetch_spy:
        try:
            spy = benchmark_daily_returns(symbol='SPY')
            return spy if len(spy) else None
        except Exception as exc:
            print(f'SPY benchmark unavailable ({exc}); cash benchmark only.', file=sys.stderr)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', default=None)
    ap.add_argument('--trades', default=None)
    ap.add_argument('--equity', default=None)
    ap.add_argument('--benchmark-csv', default=None)
    ap.add_argument('--fetch-spy', action='store_true')
    ap.add_argument('--judge-from', default=None, help='default: manifest judge_from')
    ap.add_argument('--manifest', default=MANIFEST_PATH)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    manifest, check = None, None
    if os.path.exists(args.manifest):
        manifest = load_manifest(args.manifest)
        check = verify_manifest(manifest)
    judge_from = args.judge_from or (manifest or {}).get('judge_from') or '2026-12-16'

    frames = []
    if args.events:
        frames.append(trades_from_events(load_rows(args.events)))
    if args.trades:
        frames.append(normalize_trades(load_rows(args.trades)))
    trades = pd.concat(frames).sort_values('date').reset_index(drop=True) if frames \
        else normalize_trades([])
    equity = equity_series(load_rows(args.equity)) if args.equity else None
    report = evaluate_holdout(trades, judge_from, equity=equity,
                              benchmark_returns=_benchmark(args))
    if args.json:
        print(json.dumps({'manifest_check': check, 'report': report}, indent=2, default=str))
    else:
        print(format_holdout(report, check))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

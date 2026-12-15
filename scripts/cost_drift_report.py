#!/usr/bin/env python3
"""Weekly execution cost-drift report (issue #14).

Reads data/live_engine_events.jsonl fill_slippage / order_failed events and
compares realised spread/slippage with the backtest cost model.

Usage: python3 scripts/cost_drift_report.py [--events PATH] [--weeks N] [--json]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.cost_drift import EVENT_LOG, format_cost_drift, load_events, weekly_cost_drift


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--events', default=EVENT_LOG)
    ap.add_argument('--weeks', type=int, default=8)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()
    report = weekly_cost_drift(load_events(args.events), weeks=args.weeks)
    print(json.dumps(report, indent=2) if args.json else format_cost_drift(report))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Weekly execution cost-drift report (issue #14).

Aggregates the engine's per-fill ``fill_slippage`` events (and classified
``order_failed`` events) from data/live_engine_events.jsonl and compares
realised spread/slippage with the cost model strategies were backtested
under (core.costs). Drift = realised mean minus model assumption; a
persistently positive drift means backtests are flattering live fills.
"""

import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional

from .costs import cost_for

EVENT_LOG = os.path.join('data', 'live_engine_events.jsonl')


def load_events(path: str = EVENT_LOG) -> List[Dict]:
    rows = []
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return rows


def _parse_ts(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None


def _asset_class(event: Dict) -> str:
    ac = event.get('asset_class')
    if ac:
        return str(ac)
    sym = str(event.get('symbol') or '').upper()
    if sym.startswith(('XAU', 'XAG')):
        return 'metals'
    if '_' in sym:
        return 'forex'
    if '/' in sym:
        return 'crypto'
    return 'stocks'


def _stats(values: List[float]) -> Dict:
    if not values:
        return {'n': 0, 'mean': None, 'median': None, 'p90': None, 'max': None}
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    p90 = ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)]
    return {'n': len(values), 'mean': sum(values) / len(values),
            'median': median, 'p90': p90, 'max': ordered[-1]}


def weekly_cost_drift(events: Iterable[Dict], weeks: int = 8,
                      now: Optional[datetime] = None) -> Dict:
    """Per-ISO-week, per-asset-class realised vs modelled execution costs."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(weeks=max(1, weeks))
    fills: Dict = defaultdict(list)
    failures: Dict = defaultdict(Counter)
    for e in events:
        at = _parse_ts(e.get('at'))
        if at is None:
            continue
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        if at < cutoff:
            continue
        iso = at.isocalendar()
        week = f'{iso[0]}-W{iso[1]:02d}'
        if e.get('event') == 'fill_slippage' and e.get('slippage_bps') is not None:
            fills[(week, _asset_class(e))].append(e)
        elif e.get('event') == 'order_failed':
            failures[week][str(e.get('reason_code') or 'unclassified')] += 1

    rows = []
    for (week, ac), evs in sorted(fills.items()):
        model = cost_for(ac)
        slip = _stats([float(e['slippage_bps']) for e in evs])
        spreads = [float(e['spread_bps']) for e in evs if e.get('spread_bps') is not None]
        spread = _stats(spreads)
        rows.append({
            'week': week,
            'asset_class': ac,
            'fills': slip['n'],
            'slippage_bps': slip,
            'model_slippage_bps': model.slippage_bps,
            'slippage_drift_bps': (slip['mean'] - model.slippage_bps) if slip['mean'] is not None else None,
            'spread_bps': spread,
            'model_spread_bps': model.spread_bps,
            'spread_drift_bps': (spread['mean'] - model.spread_bps) if spread['mean'] is not None else None,
            # Flag when realised slippage is at least double the model (and
            # materially worse in absolute terms) over >=5 fills.
            'drift_alert': bool(slip['n'] >= 5 and slip['mean'] is not None
                                and slip['mean'] > max(2 * model.slippage_bps,
                                                       model.slippage_bps + 5.0)),
        })
    return {
        'generated_at': now.isoformat(timespec='seconds'),
        'weeks': weeks,
        'rows': rows,
        'order_failures_by_week': {w: dict(c) for w, c in sorted(failures.items())},
    }


def format_cost_drift(report: Dict) -> str:
    lines = [f"Execution cost drift (last {report['weeks']} weeks, "
             f"generated {report['generated_at']})"]
    if not report['rows']:
        lines.append('No fill_slippage events in window.')
    for r in report['rows']:
        slip, spread = r['slippage_bps'], r['spread_bps']
        lines.append(
            f"{r['week']} {r['asset_class']:<7} fills={r['fills']:<3} "
            f"slippage mean={slip['mean']:.2f}bps median={slip['median']:.2f} "
            f"p90={slip['p90']:.2f} model={r['model_slippage_bps']:.2f} "
            f"drift={r['slippage_drift_bps']:+.2f}bps"
            + (f" spread mean={spread['mean']:.2f}bps model={r['model_spread_bps']:.2f} "
               f"drift={r['spread_drift_bps']:+.2f}bps" if spread['mean'] is not None else '')
            + ('  <-- DRIFT ALERT' if r['drift_alert'] else ''))
    for week, counts in report['order_failures_by_week'].items():
        lines.append(f"{week} order_failed: " +
                     ', '.join(f'{k}={v}' for k, v in sorted(counts.items())))
    return '\n'.join(lines)

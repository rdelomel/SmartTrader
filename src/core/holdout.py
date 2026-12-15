"""Holdout freeze manifest + forward evaluation (issue #8).

The frozen live strategy set is judged only on data from ``judge_from``
onward. The manifest pins SHA256 hashes of the frozen configs so any silent
re-selection / parameter drift is visible instead of quietly contaminating
the holdout.
"""

import hashlib
import json
import os
import subprocess
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import yaml

from .metrics import summarize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST_PATH = os.path.join(ROOT, 'config', 'holdout_manifest.json')
FROZEN_FILES = ('config/live_strategy.yaml', 'config/risk_limits.yaml')
STRATEGY_CODE_FILES = ('src/core/strategies.py', 'src/core/live_engine.py',
                       'src/core/risk_governor.py', 'src/core/costs.py')
SELECTION_NOTE = (
    'Selection-adjusted note: the frozen set survived a search over thousands of '
    'configurations and manual pruning on out-of-sample data, so pre-freeze '
    'expectancy is upward-biased. Only post-freeze forward results count as '
    'evidence; do not re-select parameters on holdout data.'
)
DEFAULT_GATES = {'min_trades': 50, 'min_expectancy_r': 0.10, 'min_pct_profitable_months': 70.0,
                 'min_months': 3}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(root: str = ROOT) -> Optional[str]:
    try:
        out = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def build_manifest(root: str = ROOT, frozen_at: str = '2026-12-16',
                   judge_from: Optional[str] = None) -> Dict:
    judge_from = judge_from or frozen_at
    files = {}
    for rel in FROZEN_FILES + STRATEGY_CODE_FILES:
        path = os.path.join(root, rel)
        files[rel] = _sha256(path) if os.path.exists(path) else None
    combined = hashlib.sha256(
        ''.join(f'{rel}:{files[rel]}\n' for rel in sorted(files)).encode()).hexdigest()
    strategies = []
    live_path = os.path.join(root, 'config', 'live_strategy.yaml')
    if os.path.exists(live_path):
        with open(live_path, encoding='utf-8') as f:
            live = yaml.safe_load(f) or {}
        for s in live.get('strategies', []):
            strategies.append({k: s.get(k) for k in
                               ('symbol', 'asset_class', 'strategy', 'timeframe',
                                'params', 'risk_pct', 'allow_short', 'probation')})
    return {
        'version': 1,
        'frozen_at': frozen_at,
        'judge_from': judge_from,
        'git_sha': _git_sha(root),
        'files_sha256': files,
        'combined_sha256': combined,
        'strategies': strategies,
        'note': SELECTION_NOTE,
    }


def write_manifest(path: str = MANIFEST_PATH, root: str = ROOT,
                   frozen_at: str = '2026-12-16', judge_from: Optional[str] = None) -> Dict:
    manifest = build_manifest(root=root, frozen_at=frozen_at, judge_from=judge_from)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')
    return manifest


def load_manifest(path: str = MANIFEST_PATH) -> Dict:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def verify_manifest(manifest: Optional[Dict] = None, root: str = ROOT,
                    path: str = MANIFEST_PATH) -> Dict:
    """Return {'ok': bool, 'drift': [relpath...], 'missing': [...]}.

    Drift = a frozen file's current hash differs from the manifest. Any drift
    means the thing being judged is no longer the thing that was frozen.
    """
    manifest = manifest if manifest is not None else load_manifest(path)
    drift, missing = [], []
    for rel, expected in (manifest.get('files_sha256') or {}).items():
        full = os.path.join(root, rel)
        if not os.path.exists(full):
            missing.append(rel)
        elif expected is None or _sha256(full) != expected:
            drift.append(rel)
    return {'ok': not drift and not missing, 'drift': drift, 'missing': missing,
            'frozen_at': manifest.get('frozen_at'), 'judge_from': manifest.get('judge_from'),
            'git_sha': manifest.get('git_sha')}


# ── input loading ─────────────────────────────────────────────────────────────

_TIME_KEYS = ('exit_time', 'closed_at', 'close_time', 'at', 'date', 'time', 'timestamp')
_PNL_KEYS = ('pnl', 'profit', 'realized_pnl', 'net_pnl')
_R_KEYS = ('r', 'r_multiple', 'pnl_r')


def _pick(row: Dict, keys) -> Optional[object]:
    for k in keys:
        if row.get(k) is not None:
            return row[k]
    return None


def normalize_trades(rows: Iterable[Dict]) -> pd.DataFrame:
    """Normalize trade dicts (CSV/JSON/event-derived) to date/pnl/r columns."""
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        when, pnl, r = _pick(row, _TIME_KEYS), _pick(row, _PNL_KEYS), _pick(row, _R_KEYS)
        if when is None or (pnl is None and r is None):
            continue
        out.append({'date': pd.to_datetime(when, utc=True).tz_localize(None),
                    'pnl': float(pnl) if pnl is not None else np.nan,
                    'r': float(r) if r is not None else np.nan,
                    'symbol': row.get('symbol'), 'strategy': row.get('strategy')})
    df = pd.DataFrame(out, columns=['date', 'pnl', 'r', 'symbol', 'strategy'])
    return df.sort_values('date').reset_index(drop=True) if not df.empty else df


def trades_from_events(events: Iterable[Dict]) -> pd.DataFrame:
    """Closed trades from live_engine_events.jsonl entry/exit pairs."""
    from collections import defaultdict
    open_by_sym, rows = defaultdict(list), []
    for e in events:
        if e.get('event') == 'entry':
            open_by_sym[e.get('symbol')].append(e)
        elif e.get('event') == 'exit' and open_by_sym[e.get('symbol')]:
            en = open_by_sym[e['symbol']].pop(0)
            risk_usd = (en.get('risk_pct', 0) / 100 * en['equity']
                        if en.get('equity') and en.get('risk_pct') else None)
            rows.append({'date': e.get('at'), 'pnl': e.get('pnl'),
                         'r': e['pnl'] / risk_usd if risk_usd and e.get('pnl') is not None else None,
                         'symbol': e.get('symbol'), 'strategy': en.get('strategy')})
    return normalize_trades(rows)


def load_rows(path: str) -> List[Dict]:
    if path.endswith('.csv'):
        return pd.read_csv(path).to_dict('records')
    with open(path, encoding='utf-8') as f:
        if path.endswith(('.jsonl', '.ndjson')):
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
    if isinstance(data, dict):
        for key in ('trades', 'closed_trades', 'rows', 'data'):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return data


def equity_series(rows: Iterable[Dict]) -> pd.Series:
    pts = {}
    for row in rows:
        when = _pick(row, _TIME_KEYS)
        eq = row.get('equity', row.get('balance', row.get('value')))
        if isinstance(eq, dict):  # equity_curve.jsonl: {broker: equity}
            eq = sum(eq.values())
        if when is not None and eq is not None:
            pts[pd.to_datetime(when, utc=True).tz_localize(None)] = float(eq)
    return pd.Series(pts).sort_index() if pts else pd.Series(dtype=float)


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_holdout(trades: pd.DataFrame, judge_from: str,
                     equity: Optional[pd.Series] = None,
                     benchmark_returns: Optional[pd.Series] = None,
                     gates: Optional[Dict] = None) -> Dict:
    gates = {**DEFAULT_GATES, **(gates or {})}
    cut = pd.Timestamp(judge_from)
    t = trades[trades['date'] >= cut].copy() if not trades.empty else trades
    n = len(t)
    has_r = bool(n and t['r'].notna().any())
    series = t['r'] if has_r else t['pnl']
    wins, losses = series[series > 0].sum(), -series[series < 0].sum()
    monthly = t.groupby(t['date'].dt.to_period('M'))['pnl' if t['pnl'].notna().any() else 'r'].sum() \
        if n else pd.Series(dtype=float)
    pct_months = float((monthly > 0).mean() * 100) if len(monthly) else 0.0

    eq = equity[equity.index >= cut] if equity is not None and len(equity) else pd.Series(dtype=float)
    daily = eq.resample('1D').last().dropna().pct_change().dropna() if len(eq) >= 2 else pd.Series(dtype=float)
    bench = None
    if benchmark_returns is not None and len(benchmark_returns):
        bench = benchmark_returns[benchmark_returns.index >= cut]
        if len(daily):
            bench = bench.reindex(daily.index).dropna()
    summary = summarize(daily, None, bench) if len(daily) else {}
    if not len(daily) and bench is not None and len(bench):
        summary['benchmark_total_return_pct'] = float((1 + bench).prod() - 1) * 100
    # Drawdown: equity curve if supplied, else cumulative R/$ from trades.
    if len(eq) >= 2:
        dd_pct = float((1 - eq / eq.cummax()).max() * 100)
    elif n:
        curve = series.fillna(0).cumsum()
        dd_pct = float((curve.cummax() - curve).max())
    else:
        dd_pct = 0.0

    checks = {
        'min_trades': {'value': n, 'gate': gates['min_trades'], 'pass': n >= gates['min_trades']},
        'min_months': {'value': int(len(monthly)), 'gate': gates['min_months'],
                       'pass': len(monthly) >= gates['min_months']},
        'expectancy_r': {'value': float(t['r'].mean()) if has_r else None,
                         'gate': gates['min_expectancy_r'],
                         'pass': bool(has_r and t['r'].mean() >= gates['min_expectancy_r'])},
        'pct_profitable_months': {'value': pct_months, 'gate': gates['min_pct_profitable_months'],
                                  'pass': pct_months >= gates['min_pct_profitable_months']},
    }
    if n < gates['min_trades'] or len(monthly) < gates['min_months'] or not has_r:
        verdict = 'INSUFFICIENT DATA'
    elif all(c['pass'] for c in checks.values()):
        verdict = 'PASS'
    else:
        verdict = 'FAIL'
    return {
        'judge_from': str(cut.date()), 'trades': n,
        'expectancy_r': float(t['r'].mean()) if has_r else None,
        'expectancy_usd': float(t['pnl'].mean()) if n and t['pnl'].notna().any() else None,
        'profit_factor': float(wins / losses) if losses > 0 else (float('inf') if wins > 0 else 0.0),
        'win_rate_pct': float((series > 0).mean() * 100) if n else 0.0,
        'max_drawdown_pct': dd_pct if len(eq) >= 2 else None,
        'max_drawdown_units': None if len(eq) >= 2 else dd_pct,
        'sharpe': summary.get('sharpe'),
        'total_return_pct': summary.get('total_return_pct'),
        'benchmark_cash_total_return_pct': 0.0,
        'benchmark_spy_total_return_pct': summary.get('benchmark_total_return_pct'),
        'excess_vs_spy_pct': summary.get('excess_vs_benchmark_pct'),
        'months': int(len(monthly)), 'pct_profitable_months': pct_months,
        'gates': checks, 'verdict': verdict, 'note': SELECTION_NOTE,
    }


def format_holdout(report: Dict, manifest_check: Optional[Dict] = None) -> str:
    def fmt(x, nd=3):
        return 'n/a' if x is None else f'{x:.{nd}f}'
    lines = [f"Holdout evaluation from {report['judge_from']} (forward data only)"]
    if manifest_check is not None:
        lines.append('Manifest: OK (frozen config unchanged)' if manifest_check['ok'] else
                     f"Manifest DRIFT: {manifest_check['drift'] + manifest_check['missing']} "
                     '— judged config differs from frozen config!')
    lines += [
        f"Trades: {report['trades']}  months: {report['months']}  "
        f"win rate: {fmt(report['win_rate_pct'], 1)}%  PF: {fmt(report['profit_factor'], 2)}",
        f"Expectancy: {fmt(report['expectancy_r'])}R / ${fmt(report['expectancy_usd'], 2)} per trade",
        f"Max drawdown: {fmt(report['max_drawdown_pct'], 2)}% "
        f"(trade-curve units: {fmt(report['max_drawdown_units'], 2)})  Sharpe: {fmt(report['sharpe'], 2)}",
        f"Return: {fmt(report['total_return_pct'], 2)}% vs cash 0.00% vs SPY "
        f"{fmt(report['benchmark_spy_total_return_pct'], 2)}% "
        f"(excess vs SPY {fmt(report['excess_vs_spy_pct'], 2)}%)",
        f"Profitable months: {fmt(report['pct_profitable_months'], 1)}%",
    ]
    for name, c in report['gates'].items():
        lines.append(f"  [{'PASS' if c['pass'] else 'FAIL'}] {name}: {fmt(c['value'])} (gate {c['gate']})")
    lines += [f"Verdict: {report['verdict']}", report['note']]
    return '\n'.join(lines)

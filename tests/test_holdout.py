"""Tests for issue #8 holdout freeze: manifest drift, SPY benchmark wiring,
holdout filtering/gates/insufficient-data. No network."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.core.config_manager import ConfigManager
from src.core.data import benchmark_daily_returns
from src.core.holdout import (build_manifest, evaluate_holdout, load_manifest,
                              normalize_trades, trades_from_events,
                              verify_manifest, write_manifest)
from src.core.risk_governor import load_limits
from src.core.walk_forward import WalkForwardResult

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _trades(start, n, r=0.2, pnl=10.0, freq='3D'):
    dates = pd.date_range(start, periods=n, freq=freq)
    return normalize_trades([{'date': str(d.date()), 'pnl': pnl, 'r': r} for d in dates])


# ── manifest ─────────────────────────────────────────────────────────────────

def test_committed_manifest_matches_frozen_config():
    manifest = load_manifest(os.path.join(ROOT, 'config', 'holdout_manifest.json'))
    assert manifest['frozen_at'] == '2026-12-16'
    assert manifest['judge_from'] == '2026-12-16'
    assert len(manifest['strategies']) == 7
    assert verify_manifest(manifest, root=ROOT)['ok']
    limits = load_limits()
    assert str(limits['holdout']['frozen_at']) == '2026-12-16'
    assert str(limits['holdout']['judge_from']) == '2026-12-16'


def test_manifest_drift_detected(tmp_path):
    for rel in ('config/live_strategy.yaml', 'config/risk_limits.yaml', 'src/core/strategies.py',
                'src/core/live_engine.py', 'src/core/risk_governor.py', 'src/core/costs.py'):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(open(os.path.join(ROOT, rel)).read())
    manifest = write_manifest(path=str(tmp_path / 'm.json'), root=str(tmp_path))
    assert verify_manifest(manifest, root=str(tmp_path))['ok']
    with open(tmp_path / 'config' / 'live_strategy.yaml', 'a') as f:
        f.write('\n# silent re-selection\n')
    result = verify_manifest(manifest, root=str(tmp_path))
    assert not result['ok']
    assert result['drift'] == ['config/live_strategy.yaml']


def test_build_manifest_hashes_and_summary():
    m = build_manifest(root=ROOT)
    assert m['combined_sha256'] and len(m['combined_sha256']) == 64
    assert all(v and len(v) == 64 for v in m['files_sha256'].values())
    assert {s['symbol'] for s in m['strategies']} == {
        'AUD_USD', 'NZD_USD', 'USD_JPY', 'XAU_USD', 'AAPL', 'MSFT', 'NVDA'}


# ── SPY benchmark wiring (synthetic, no network) ─────────────────────────────

def test_benchmark_daily_returns_injectable_loader():
    idx = pd.date_range('2026-01-01', periods=5, freq='D')
    closes = [100, 101, 99, 102, 102]
    loader = lambda s, ac, tf, y: pd.DataFrame({'close': closes}, index=idx)  # noqa: E731
    rets = benchmark_daily_returns(loader=loader)
    assert len(rets) == 4
    assert rets.iloc[0] == pytest.approx(0.01)
    assert benchmark_daily_returns(loader=lambda *a: pd.DataFrame()).empty


def test_allocate_passes_spy_benchmark_to_estimate():
    idx = pd.date_range('2024-01-01', periods=120, freq='D')
    result = WalkForwardResult(
        symbol='SPY', asset_class='stocks', strategy='donchian_trend', timeframe='1d',
        folds=[], live_params={}, oos={'trades': 60, 'profit_factor': 1.5, 'expectancy_r': 0.15,
                             'win_rate_pct': 55, 'sharpe': 1.0, 'max_drawdown_pct': 2.0,
                             'pct_profitable_folds': 80},
        oos_daily_returns=pd.Series(0.001, index=idx), exposure=0.5)
    result.oos_trades = pd.DataFrame({'r': [0.2] * 60})
    spy = pd.Series(0.0001, index=idx)
    _, estimate = ConfigManager().allocate([result], benchmark_returns=spy)
    assert estimate['benchmark_cash_total_return_pct'] == 0.0
    assert estimate['benchmark_total_return_pct'] > 0
    assert estimate['excess_vs_benchmark_pct'] > 0


# ── holdout evaluation ───────────────────────────────────────────────────────

def test_holdout_filters_pre_freeze_trades():
    trades = pd.concat([_trades('2026-11-01', 10), _trades('2026-12-16', 10)])
    report = evaluate_holdout(trades, '2026-12-16')
    assert report['trades'] == 10
    assert report['verdict'] == 'INSUFFICIENT DATA'


def test_holdout_insufficient_data_small_sample():
    report = evaluate_holdout(_trades('2026-12-16', 5), '2026-12-16')
    assert report['verdict'] == 'INSUFFICIENT DATA'
    assert not report['gates']['min_trades']['pass']


def test_holdout_pass_and_spy_comparison():
    trades = _trades('2026-12-16', 60, r=0.2, pnl=20.0, freq='2D')
    idx = pd.date_range('2026-12-16', periods=130, freq='D')
    equity = pd.Series(100_000 * (1.001 ** np.arange(130)), index=idx)
    spy = pd.Series(0.0001, index=idx)
    report = evaluate_holdout(trades, '2026-12-16', equity=equity, benchmark_returns=spy)
    assert report['verdict'] == 'PASS'
    assert report['expectancy_r'] == pytest.approx(0.2)
    assert report['benchmark_spy_total_return_pct'] > 0
    assert report['excess_vs_spy_pct'] > 0
    assert report['max_drawdown_pct'] == 0.0
    assert 'Selection-adjusted' in report['note']


def test_holdout_fail_low_expectancy():
    trades = _trades('2026-12-16', 60, r=0.01, pnl=1.0, freq='2D')
    report = evaluate_holdout(trades, '2026-12-16')
    assert report['verdict'] == 'FAIL'
    assert not report['gates']['expectancy_r']['pass']


def test_holdout_no_r_is_insufficient_not_pass():
    trades = normalize_trades([{'date': str(d.date()), 'pnl': 50.0}
                               for d in pd.date_range('2026-12-16', periods=60, freq='2D')])
    report = evaluate_holdout(trades, '2026-12-16')
    assert report['expectancy_r'] is None
    assert report['expectancy_usd'] == 50.0
    assert report['verdict'] == 'INSUFFICIENT DATA'


def test_trades_from_events_pairs_and_r():
    events = [
        {'event': 'entry', 'symbol': 'AUD_USD', 'strategy': 'rsi_reversion',
         'risk_pct': 0.5, 'equity': 100_000, 'at': '2026-12-20T00:00:00'},
        {'event': 'exit', 'symbol': 'AUD_USD', 'pnl': 250.0, 'at': '2026-12-21T00:00:00'},
        {'event': 'entry', 'symbol': 'NVDA', 'strategy': 'rsi_reversion',
         'risk_pct': 0.2, 'equity': 100_000, 'at': '2026-12-20T00:00:00'},
    ]
    trades = trades_from_events(events)
    assert len(trades) == 1
    assert trades.iloc[0]['r'] == 0.5

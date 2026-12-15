"""Regression tests for GitHub issues #7-#16 fix pass (2026-12-16)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from src.core.config_manager import ConfigManager
from src.core.live_engine import LiveEngine, Position, evaluate_bar, resolve_take_profit_r
from src.core.metrics import summarize
from src.core.risk_governor import load_limits
from src.core.runner import assert_live_armed, broker_mode, legacy_enabled
from src.core.strategies import generate
from src.core.walk_forward import WalkForwardResult
from src.monitoring.reporting import TradingReporter

PARAMS = {'entry_n': 20, 'exit_n': 10, 'stop_atr': 5.0, 'trail_atr': 1.0, 'trend_ema': 0}


def _df(closes):
    idx = pd.date_range('2020-01-01', periods=len(closes), freq='D')
    c = np.asarray(closes, float)
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame({'open': o, 'high': np.maximum(o, c) + 0.5,
                         'low': np.minimum(o, c) - 0.5, 'close': c, 'volume': 0}, index=idx)


# ── #7 TP parity ─────────────────────────────────────────────────────────────
def test_take_profit_single_source_defaults_off():
    limits = load_limits()
    assert limits['per_trade']['take_profit_r'] == 0.0
    assert resolve_take_profit_r(limits) == 0.0
    df = _df(100 + np.cumsum(np.ones(80)))
    assert generate('donchian_trend', df, PARAMS).take_profit_r == 0.0
    assert generate('donchian_trend', df, dict(PARAMS, take_profit_r=3.0)).take_profit_r == 3.0


def test_gates_raised_and_holdout_fields_present():
    limits = load_limits()
    g = limits['strategy_acceptance']
    assert g['min_oos_trades'] >= 50
    assert g['min_oos_expectancy_r'] >= 0.10
    assert g['min_pct_profitable_folds'] >= 0.7
    assert 'frozen_at' in limits['holdout'] and 'judge_from' in limits['holdout']


# ── #10 trailing stop ────────────────────────────────────────────────────────
def test_evaluate_bar_trailing_stop_ratchet_no_self_bug():
    closes = list(100 + np.arange(60, dtype=float))  # steady uptrend
    df = _df(closes)
    pos = Position(symbol='SPY', asset_class='stocks', broker='alpaca', strategy='donchian_trend',
                   timeframe='1d', params=PARAMS, allow_short=False, direction=1, units=1,
                   entry_price=120.0, entry_time='2020-01-01', stop=100.0,
                   initial_stop_dist=20.0, extreme=120.0, risk_pct=0.5, trade_id='t1')
    action = evaluate_bar('donchian_trend', PARAMS, False, df, pos)
    assert pos.stop > 100.0  # ratcheted up
    assert action is None or action.get('stop_updated') is True


class _Broker:
    def __init__(self, equity=100_000.0, quote=None):
        self.equity = equity
        self.prices = {}
        self.positions = {}
        self.orders = []
        self.quote = quote
        self.modified = []

    def get_account_balance(self):
        return {'equity': self.equity}

    def get_open_positions(self):
        return [{'symbol': s, 'side': 'buy' if p['d'] > 0 else 'sell', 'quantity': p['units'],
                 'entry_price': p['price'], 'stop_loss': p.get('stop'),
                 'broker_trade_id': p.get('tid')} for s, p in self.positions.items()]

    def get_current_price(self, symbol):
        return self.prices.get(symbol, 0.0)

    def get_quote(self, symbol):
        return self.quote or {}

    def place_order(self, symbol, side, quantity, order_type, stop_loss=None, take_profit=None, **kw):
        d = 1 if side.value == 'buy' else -1
        price = self.prices[symbol]
        self.orders.append((symbol, d, quantity, price, stop_loss, take_profit))
        self.positions[symbol] = {'d': d, 'units': quantity, 'price': price, 'stop': stop_loss, 'tid': 'bt1'}
        return {'success': True, 'price': price}

    def modify_trade_exits(self, trade_id, stop_loss=None, take_profit=None, instrument=None):
        self.modified.append((trade_id, stop_loss))
        return True

    def close_position(self, symbol, side=None):
        return self.positions.pop(symbol, None) is not None

    def is_market_open(self, symbol=None):
        return True


class _Provider:
    def __init__(self, df):
        self.df = df

    def load(self, symbol, asset_class, timeframe, years):
        return self.df


def _engine(tmp_path, df, broker, symbol='SPY', asset_class='stocks', broker_name='alpaca', limits=None):
    cfg = {'version': 1, 'strategies': [{
        'symbol': symbol, 'asset_class': asset_class, 'strategy': 'donchian_trend',
        'timeframe': '1d', 'params': dict(PARAMS, trail_atr=0.0), 'risk_pct': 0.5,
        'allow_short': asset_class in ('forex', 'metals'),
    }]}
    path = tmp_path / 'live_strategy.yaml'
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    return LiveEngine({broker_name: broker}, provider=_Provider(df), config_path=str(path),
                      state_path=str(tmp_path / 'state.json'), event_log=str(tmp_path / 'events.jsonl'),
                      governor_dir=str(tmp_path), limits=limits)


def test_push_broker_stop_uses_modify_api(tmp_path):
    broker = _Broker()
    broker.positions['SPY'] = {'d': 1, 'units': 1, 'price': 100.0, 'stop': 90.0, 'tid': 'bt1'}
    engine = _engine(tmp_path, _df([100.0] * 80), broker)
    engine._last_broker_positions = {'alpaca': engine._broker_positions('alpaca')}
    pos = Position(symbol='SPY', asset_class='stocks', broker='alpaca', strategy='donchian_trend',
                   timeframe='1d', params=PARAMS, allow_short=False, direction=1, units=1,
                   entry_price=100.0, entry_time='2020-01-01', stop=95.0,
                   initial_stop_dist=10.0, extreme=110.0, risk_pct=0.5, trade_id='t1')
    assert engine._push_broker_stop(pos) is True
    assert broker.modified == [('bt1', 95.0)]


# ── #12 arming gate ──────────────────────────────────────────────────────────
def test_live_arming_gate():
    paper = {'OANDA_ENVIRONMENT': 'practice'}
    assert broker_mode('oanda', paper) == 'paper'
    assert assert_live_armed('oanda', 'acct1', paper) == 'paper'
    live = {'OANDA_ENVIRONMENT': 'live'}
    with pytest.raises(SystemExit):
        assert_live_armed('oanda', 'acct1', live)
    armed = dict(live, ENABLE_LIVE_TRADING='true', LIVE_ACCOUNT_ALLOWLIST='acct1,acct2')
    assert assert_live_armed('oanda', 'acct1', armed) == 'live'
    with pytest.raises(SystemExit):
        assert_live_armed('oanda', 'other', armed)
    with pytest.raises(SystemExit):
        assert_live_armed('oanda', 'acct1', dict(armed, SMARTTRADER_ENGINE='v1'))
    assert legacy_enabled({'ENABLE_LEGACY_ENGINE': 'true'})
    assert not legacy_enabled({})


# ── #14 spread check / #16 cooldown + Friday filter ─────────────────────────
def test_spread_check_rejects_wide_spread(tmp_path):
    broker = _Broker(quote={'bid': 99.0, 'ask': 101.0})  # ~200bps vs 2bps model
    broker.prices['SPY'] = 100.0
    engine = _engine(tmp_path, _df([100.0] * 80), broker)
    act = {'symbol': 'SPY', 'asset_class': 'stocks', 'direction': 1, 'stop_dist': 5.0,
           'strategy': 'donchian_trend', 'timeframe': '1d', 'params': PARAMS,
           'allow_short': False, 'risk_pct': 0.5}
    now = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)  # Wednesday
    assert engine._open(act, {'alpaca': 100_000.0}, {'alpaca': {}}, now) is True
    assert broker.orders == []
    assert engine.state.counters.get('rejected: spread too wide') == 1


def test_cooldown_and_friday_filter(tmp_path):
    broker = _Broker()
    engine = _engine(tmp_path, _df([100.0] * 80), broker, symbol='AUD_USD',
                     asset_class='forex', broker_name='oanda')
    wed = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    fri_late = datetime(2026, 12, 18, 19, 0, tzinfo=timezone.utc)
    assert engine._entry_blocked('AUD_USD', 'forex', wed) is None
    assert engine._entry_blocked('AUD_USD', 'forex', fri_late) == 'weekend close filter'
    engine.state.cooldown_until['AUD_USD'] = (wed + timedelta(days=1)).isoformat()
    assert engine._entry_blocked('AUD_USD', 'forex', wed) == 'cooldown after stop-out'


# ── #11 portfolio governor ───────────────────────────────────────────────────
def test_portfolio_governor_aggregates_across_brokers(tmp_path):
    broker = _Broker()
    engine = _engine(tmp_path, _df([100.0] * 80), broker)
    engine.portfolio_governor.update_equity(200_000.0, datetime(2026, 12, 16, tzinfo=timezone.utc))
    actions = engine.portfolio_governor.update_equity(189_000.0, datetime(2026, 12, 16, tzinfo=timezone.utc))
    assert 'flatten_all' in actions  # 5.5% drawdown on total equity halts
    view = engine._governor_view({'alpaca': 100_000.0, 'oanda': 100_000.0},
                                 {'alpaca': {}, 'oanda': {}})
    assert view == []


# ── #9 reporting reconciliation ──────────────────────────────────────────────
class _Storage:
    def __init__(self, trades):
        self.trades = trades

    def get_all_trades(self, limit=None):
        return self.trades


def test_period_profit_factor_reconciles_with_general():
    now = datetime.now()
    trades = [
        {'status': 'closed', 'pnl': 100.0, 'side': 'buy', 'strategy': 'v2_x',
         'entry_time': now.isoformat(), 'exit_time': now.isoformat()},
        {'status': 'closed', 'pnl': -50.0, 'side': 'buy', 'strategy': 'v2_x',
         'entry_time': now.isoformat(), 'exit_time': now.isoformat()},
    ]
    report = TradingReporter(_Storage(trades), initial_equity=100_000.0).generate_report()
    assert report['general']['profit_factor'] == pytest.approx(2.0)
    assert report['periods']['all']['profit_factor'] == pytest.approx(2.0)
    assert report['periods']['year']['profit_factor'] == pytest.approx(2.0)
    assert report['last_trade_at'] is not None
    # Equity curve ends at initial + net profit.
    assert report['equity_curve'][-1]['equity'] == pytest.approx(100_050.0)


# ── #3/#8 portfolio aggregation + benchmark ──────────────────────────────────
def test_portfolio_returns_common_dates_and_trade_stats():
    idx_long = pd.date_range('2020-01-01', periods=800, freq='D')
    idx_short = pd.date_range('2021-06-01', periods=200, freq='D')
    def res(symbol, idx):
        return WalkForwardResult(
            symbol=symbol, asset_class='stocks', strategy='donchian_trend', timeframe='1d',
            oos={'sharpe': 1.0}, folds=[], live_params={},
            oos_daily_returns=pd.Series(0.001, index=idx), exposure=0.5,
            oos_trades=pd.DataFrame({'r': [1.0, -0.5, 2.0]}))
    cm = ConfigManager.__new__(ConfigManager)
    cm.limits = load_limits()
    chosen = [res('SPY', idx_long), res('QQQ', idx_short)]
    risks, estimate = cm.allocate(chosen)
    assert estimate['trades'] == 6
    assert estimate['profit_factor'] > 0
    assert estimate['benchmark_cash_total_return_pct'] == 0.0
    rets = ConfigManager._portfolio_returns(chosen, risks)
    assert rets.index[0] >= idx_short[0]  # common window only


def test_summarize_benchmark():
    idx = pd.date_range('2024-01-01', periods=10, freq='D')
    out = summarize(pd.Series(0.01, index=idx), benchmark_returns=pd.Series(0.005, index=idx))
    assert out['excess_vs_benchmark_pct'] > 0
    assert out['excess_vs_cash_pct'] == out['total_return_pct']

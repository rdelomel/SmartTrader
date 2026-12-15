"""Regression tests for issues #9 (stale banner) and #14 (marketable-limit
entries, classified order failures, weekly cost-drift report)."""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from src.core.cost_drift import format_cost_drift, weekly_cost_drift
from src.core.live_engine import LiveEngine
from src.core.risk_governor import load_limits
from src.monitoring.dashboard import create_dashboard_app, _generate_unified_dashboard_html

PARAMS = {'entry_n': 20, 'exit_n': 10, 'stop_atr': 5.0, 'trail_atr': 0.0, 'trend_ema': 0}
NOW = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)  # Wednesday


def _df():
    idx = pd.date_range('2020-01-01', periods=80, freq='D')
    c = np.full(80, 100.0)
    return pd.DataFrame({'open': c, 'high': c + 0.5, 'low': c - 0.5,
                         'close': c, 'volume': 0}, index=idx)


class _Provider:
    def load(self, symbol, asset_class, timeframe, years):
        return _df()


class LimitBroker:
    """Mock broker: limit orders start working unless scripted otherwise."""

    def __init__(self, place_result=None, status_result=None):
        self.prices = {'SPY': 100.0}
        self.orders = []
        self.cancelled = []
        self.place_result = place_result
        self.status_result = status_result or {'status': 'pending', 'filled_quantity': 0, 'price': 0}

    def get_account_balance(self):
        return {'equity': 100_000.0}

    def get_open_positions(self):
        return []

    def get_current_price(self, symbol):
        return self.prices.get(symbol, 0.0)

    def get_quote(self, symbol):
        return {'bid': 99.99, 'ask': 100.01}

    def place_order(self, symbol, side, quantity, order_type, price=None,
                    stop_loss=None, take_profit=None, **kw):
        self.orders.append({'symbol': symbol, 'side': side.value, 'quantity': quantity,
                            'order_type': order_type.value, 'price': price, 'kw': kw})
        if callable(self.place_result):
            return self.place_result(self.orders[-1])
        if self.place_result is not None:
            return self.place_result
        return {'success': True, 'order_id': 'ord1', 'status': 'pending',
                'filled_quantity': 0, 'price': price}

    def get_order_status(self, order_id):
        return self.status_result

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return True

    def close_position(self, symbol, side=None):
        return True

    def is_market_open(self, symbol=None):
        return True


def _engine(tmp_path, broker, execution=None):
    cfg = {'version': 1, 'strategies': [{
        'symbol': 'SPY', 'asset_class': 'stocks', 'strategy': 'donchian_trend',
        'timeframe': '1d', 'params': PARAMS, 'risk_pct': 0.5, 'allow_short': False}]}
    path = tmp_path / 'live_strategy.yaml'
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    limits = load_limits()
    if execution:
        limits['execution'].update(execution)
    return LiveEngine({'alpaca': broker}, provider=_Provider(), config_path=str(path),
                      state_path=str(tmp_path / 'state.json'),
                      event_log=str(tmp_path / 'events.jsonl'),
                      governor_dir=str(tmp_path), limits=limits)


def _act():
    return {'symbol': 'SPY', 'asset_class': 'stocks', 'direction': 1, 'stop_dist': 5.0,
            'strategy': 'donchian_trend', 'timeframe': '1d', 'params': PARAMS,
            'allow_short': False, 'risk_pct': 0.5}


def _open(engine):
    return engine._open(_act(), {'alpaca': 100_000.0}, {'alpaca': {}}, NOW)


# ── #14 marketable-limit entries ─────────────────────────────────────────────
def test_limit_order_working_no_position_until_fill(tmp_path):
    broker = LimitBroker()
    engine = _engine(tmp_path, broker)
    assert _open(engine) is True
    order = broker.orders[0]
    assert order['order_type'] == 'limit'
    # Limit caps adverse slippage at max_slippage_bps (25) vs 100.0 ref price.
    assert order['price'] == 100.0 * (1 + 25 / 1e4)
    assert order['kw'].get('expires_at')
    assert engine.state.positions == {}
    assert 'SPY' in engine.state.working_orders
    # Duplicate entry while working is refused.
    assert _open(engine) is True
    assert len(broker.orders) == 1
    # Broker confirms fill -> position recorded for filled quantity.
    broker.status_result = {'status': 'filled', 'filled_quantity': order['quantity'],
                            'price': 100.05}
    engine._check_working_orders({'alpaca': 100_000.0}, {'alpaca': {}}, NOW)
    assert engine.state.working_orders == {}
    pos = engine.state.positions['SPY']
    assert pos['units'] == order['quantity'] and pos['entry_price'] == 100.05
    events = [json.loads(l) for l in open(tmp_path / 'events.jsonl')]
    fill = [e for e in events if e['event'] == 'fill_slippage'][0]
    assert fill['asset_class'] == 'stocks' and fill['order_type'] == 'limit'


def test_limit_order_partial_fill_cancels_remainder(tmp_path):
    broker = LimitBroker(place_result=lambda o: {
        'success': True, 'order_id': 'ord2', 'status': 'partially_filled',
        'filled_quantity': o['quantity'] / 2, 'price': 100.02})
    engine = _engine(tmp_path, broker)
    assert _open(engine) is True
    assert broker.cancelled == ['ord2']
    assert engine.state.positions['SPY']['units'] == broker.orders[0]['quantity'] / 2
    assert engine.state.counters.get('partial_fill') == 1


def test_limit_order_expires_unfilled_no_position(tmp_path):
    broker = LimitBroker()
    engine = _engine(tmp_path, broker)
    assert _open(engine) is True
    later = NOW + timedelta(seconds=181)
    engine._check_working_orders({'alpaca': 100_000.0}, {'alpaca': {}}, later)
    assert broker.cancelled == ['ord1']
    assert engine.state.working_orders == {}
    assert engine.state.positions == {}
    assert engine.state.counters.get('limit_order_expired') == 1


def test_order_failure_classified_and_no_market_fallback(tmp_path):
    broker = LimitBroker(place_result={'success': False,
                                       'error': 'insufficient buying power'})
    engine = _engine(tmp_path, broker)
    assert _open(engine) is False  # retryable, classified
    assert engine.state.counters.get('order_failed:insufficient_funds') == 1
    assert len(broker.orders) == 1  # no silent market fallback
    events = [json.loads(l) for l in open(tmp_path / 'events.jsonl')]
    failed = [e for e in events if e['event'] == 'order_failed'][0]
    assert failed['reason_code'] == 'insufficient_funds'


def test_market_order_only_when_explicitly_configured(tmp_path):
    broker = LimitBroker(place_result=lambda o: {
        'success': True, 'order_id': 'm1', 'status': 'filled',
        'filled_quantity': o['quantity'], 'price': 100.0})
    engine = _engine(tmp_path, broker, execution={'order_type': 'market'})
    assert _open(engine) is True
    assert broker.orders[0]['order_type'] == 'market'
    assert 'SPY' in engine.state.positions


def test_classify_order_error_codes():
    c = LiveEngine.classify_order_error
    assert c({'error': 'Not connected'}) == 'not_connected'
    assert c({'error': 'insufficient margin'}) == 'insufficient_funds'
    assert c({'error': 'market closed'}) == 'market_closed'
    assert c({'error': 'Unsupported order type'}) == 'invalid_order'
    assert c({'error': 'request timed out'}) == 'timeout_unknown_state'
    assert c({'error': 'order rejected by broker'}) == 'broker_rejected'
    assert c({'error': '???'}) == 'unknown'
    assert c(None) == 'unknown'


# ── #14 weekly cost drift ────────────────────────────────────────────────────
def test_weekly_cost_drift_aggregates_vs_model():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    events = []
    for i in range(6):  # stocks: model slippage 2bps, realised 10bps -> alert
        events.append({'at': (now - timedelta(days=1)).isoformat(),
                       'event': 'fill_slippage', 'symbol': 'SPY',
                       'asset_class': 'stocks', 'slippage_bps': 10.0,
                       'spread_bps': 4.0})
    events.append({'at': now.isoformat(), 'event': 'order_failed',
                   'symbol': 'SPY', 'reason_code': 'insufficient_funds'})
    events.append({'at': (now - timedelta(weeks=20)).isoformat(),
                   'event': 'fill_slippage', 'symbol': 'SPY',
                   'asset_class': 'stocks', 'slippage_bps': 99.0})
    report = weekly_cost_drift(events, weeks=8, now=now)
    assert len(report['rows']) == 1
    row = report['rows'][0]
    assert row['fills'] == 6
    assert row['slippage_bps']['mean'] == 10.0
    assert row['model_slippage_bps'] == 2.0
    assert row['slippage_drift_bps'] == 8.0
    assert row['spread_drift_bps'] == 2.0  # 4 realised vs 2 model
    assert row['drift_alert'] is True
    failures = list(report['order_failures_by_week'].values())[0]
    assert failures == {'insufficient_funds': 1}
    assert 'DRIFT ALERT' in format_cost_drift(report)


def test_cost_drift_endpoint(tmp_path):
    log = tmp_path / 'events.jsonl'
    now = datetime.now(timezone.utc)
    log.write_text(json.dumps({
        'at': now.isoformat(), 'event': 'fill_slippage', 'symbol': 'AUD_USD',
        'asset_class': 'forex', 'slippage_bps': 0.5, 'spread_bps': 1.5}) + '\n')
    app = create_dashboard_app(event_log=str(log))
    data = TestClient(app).get('/api/cost_drift?weeks=4').json()
    assert data['rows'][0]['asset_class'] == 'forex'
    assert data['rows'][0]['slippage_drift_bps'] == 0.0


# ── #9 stale banner + reconciliation ─────────────────────────────────────────
def test_stale_banner_server_rendered_and_js_wired():
    old = (datetime.now() - timedelta(days=16)).isoformat()
    html = _generate_unified_dashboard_html(
        {'general': {}, 'periods': {}, 'advanced': {}, 'last_trade_at': old})
    assert 'id="staleBanner"' in html
    assert 'style="display:flex"' in html
    assert 'No trades since' in html
    assert 'updateStaleBanner' in html and 'data.data_stale' in html
    fresh = _generate_unified_dashboard_html(
        {'general': {}, 'periods': {}, 'advanced': {},
         'last_trade_at': datetime.now().isoformat()})
    assert 'style="display:none"' in fresh.split('id="staleBanner"')[1][:200]


class _Storage:
    def __init__(self, trades):
        self.trades = trades

    def get_all_trades(self, limit=1000):
        return self.trades[:limit]

    def get_open_trades(self, symbol=None):
        return [t for t in self.trades if t.get('status') == 'open']


class _DashBroker:
    def get_account_balance(self):
        return {'equity': 100_050.0, 'balance': 100_050.0}

    def get_open_positions(self):
        return []

    def get_current_price(self, symbol):
        return 100.0


def test_dashboard_pf_and_equity_reconcile():
    now = datetime.now().isoformat()
    trades = [
        {'trade_id': '1', 'symbol': 'SPY', 'side': 'buy', 'quantity': 1,
         'entry_price': 100.0, 'exit_price': 200.0, 'pnl': 100.0,
         'status': 'closed', 'strategy': 'v2_x',
         'entry_time': now, 'exit_time': now},
        {'trade_id': '2', 'symbol': 'SPY', 'side': 'buy', 'quantity': 1,
         'entry_price': 100.0, 'exit_price': 50.0, 'pnl': -50.0,
         'status': 'closed', 'strategy': 'v2_x',
         'entry_time': now, 'exit_time': now},
    ]
    app = create_dashboard_app(storage=_Storage(trades), brokers={'alpaca': _DashBroker()})
    data = TestClient(app).get('/api/dashboard').json()
    assert data['performance']['profit_factor'] == 2.0
    assert data['report']['periods']['all']['profit_factor'] == 2.0
    assert data['report']['general']['profit_factor'] == 2.0
    # Equity curve ends at balance (initial derived as balance - realised).
    assert data['report']['equity_curve'][-1]['equity'] == 100_050.0
    assert data['data_stale'] is False
    assert data['last_trade_at'] is not None

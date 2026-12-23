"""Broker outage resilience: 2026-12-20 OANDA practice returned 520 all day
and Alpaca paper dropped connections; the engine polls every 60s, so the
clients must retry reads with backoff, stop polling a dead broker, serve
last-good balance/positions, and log a failure once rather than per poll.
No network: fake sessions only.
"""

import logging
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
import requests

from src.core.live_engine import history_fetch_allowed
from src.data.brokers.alpaca_api import AlpacaBroker
from src.data.brokers.http_resilience import (
    RETRY_STATUS, CircuitBreaker, TimeoutSession, make_retry, redact_error,
    resilient_session,
)
from src.data.brokers.oanda_api import OANDABroker


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f'{self.status_code} Server Error for url: https://example.test/v3/accounts/ACCT-SECRET-1')

    def json(self):
        return self._payload


class FakeSession:
    """Queue of responses/exceptions; records every call."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        outcome = self.outcomes.pop(0) if self.outcomes else self.outcomes_last
        self.outcomes_last = outcome
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _oanda(outcomes):
    broker = OANDABroker('test-key', account_id='ACCT-SECRET-1', testnet=True)
    broker.connected = True
    broker.session = FakeSession(outcomes)
    return broker


def _alpaca(outcomes):
    broker = AlpacaBroker('test-key', 'test-secret', testnet=True)
    broker.connected = True
    broker.session = FakeSession(outcomes)
    return broker


# ── retry policy ────────────────────────────────────────────────────────────

def test_retry_covers_520_and_only_get():
    retry = make_retry()
    assert 520 in RETRY_STATUS and 429 in RETRY_STATUS and 503 in RETRY_STATUS
    assert set(retry.status_forcelist) == set(RETRY_STATUS)
    assert retry.allowed_methods == frozenset(['GET'])  # never replay orders
    assert retry.backoff_factor >= 1.0


def test_session_applies_default_timeout():
    session = resilient_session({'X-Test': '1'})
    assert isinstance(session, TimeoutSession)
    assert session.headers['X-Test'] == '1'
    with patch.object(requests.Session, 'request', return_value='ok') as req:
        session.get('https://example.test/')
    assert req.call_args.kwargs['timeout'] == (5, 20)


# ── circuit breaker ─────────────────────────────────────────────────────────

def test_circuit_opens_blocks_then_probes_and_recovers():
    now = [1000.0]
    cb = CircuitBreaker(threshold=3, base_cooldown=60, max_cooldown=900,
                        clock=lambda: now[0])
    assert cb.allow()
    assert cb.record_failure() is False
    assert cb.record_failure() is False
    assert cb.record_failure() is True  # third consecutive failure opens it
    assert not cb.allow()
    now[0] += 61
    assert cb.allow()  # cooldown elapsed: one probe allowed
    assert cb.record_failure() is True  # probe failed: reopen, longer cooldown
    assert cb.cooldown == 120
    assert not cb.allow()
    now[0] += 121
    assert cb.allow()
    assert cb.record_success() is True  # probe succeeded: closed + reset
    assert cb.consecutive_failures == 0 and cb.cooldown == 60 and cb.allow()


def test_circuit_cooldown_caps():
    now = [0.0]
    cb = CircuitBreaker(threshold=1, base_cooldown=60, max_cooldown=900,
                        clock=lambda: now[0])
    for _ in range(10):
        cb.record_failure()
        now[0] += cb.cooldown + 1
    assert cb.cooldown == 900


def test_redact_error_strips_account_and_token():
    msg = ('520 for url: https://api-fxpractice.oanda.com/v3/accounts/ACCT-SECRET-1 '
           'Authorization: Bearer abc123')
    out = redact_error(msg, secrets=['ACCT-SECRET-1'])
    assert 'ACCT-SECRET-1' not in out and 'abc123' not in out and '520' in out


# ── OANDA behaviour during a 520 outage ─────────────────────────────────────

def test_oanda_balance_serves_last_good_and_stops_polling(caplog):
    good = FakeResponse(200, {'account': {'balance': '1000', 'NAV': '1010',
                                           'marginUsed': '0', 'marginAvailable': '1000',
                                           'unrealizedPL': '10', 'currency': 'USD',
                                           'positions': []}})
    broker = _oanda([good] + [FakeResponse(520)] * 10)
    assert broker.get_account_balance()['equity'] == 1010.0

    with caplog.at_level(logging.ERROR):
        for _ in range(6):  # six engine polls into the outage
            bal = broker.get_account_balance()
            assert bal['equity'] == 1010.0  # last-good, not zero
    # 1 good + 3 failures to open the circuit, then polls are skipped.
    assert len(broker.session.calls) == 4
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 2  # first failure + circuit opening, not per poll
    assert 'ACCT-SECRET-1' not in caplog.text


def test_oanda_positions_never_fake_flat_during_outage():
    good = FakeResponse(200, {'account': {'positions': [
        {'instrument': 'EUR_USD',
         'long': {'units': '100', 'averagePrice': '1.10', 'unrealizedPL': '5'},
         'short': {'units': '0'}}]}})
    trades = FakeResponse(200, {'trades': []})
    broker = _oanda([good, trades] + [FakeResponse(520)] * 10)
    assert len(broker.get_open_positions()) == 1
    for _ in range(5):
        positions = broker.get_open_positions()
        assert len(positions) == 1 and positions[0]['symbol'] == 'EUR_USD'


def test_oanda_recovers_after_cooldown():
    broker = _oanda([FakeResponse(520)] * 3)
    for _ in range(3):
        broker.get_account_balance()
    assert not broker.read_allowed()
    # Simulate cooldown elapsing, then a healthy probe.
    broker._circuit.open_until -= broker._circuit.cooldown + 1
    broker.session.outcomes = [FakeResponse(200, {'account': {'balance': '5', 'NAV': '5'}})]
    assert broker.get_account_balance()['equity'] == 5.0
    assert broker.read_allowed() and broker._circuit.consecutive_failures == 0


# ── Alpaca behaviour during disconnects ─────────────────────────────────────

def test_alpaca_balance_and_positions_serve_last_good():
    account = FakeResponse(200, {'portfolio_value': '2000', 'equity': '2000',
                                 'buying_power': '4000', 'account_number': 'ACCT-SECRET-2'})
    positions = FakeResponse(200, [{'symbol': 'SPY', 'qty': '2',
                                    'avg_entry_price': '500', 'unrealized_pl': '10',
                                    'market_value': '1010'}])
    down = requests.exceptions.ConnectionError('Connection aborted. RemoteDisconnected')
    broker = _alpaca([account, positions] + [down] * 10)
    assert broker.get_account_balance()['equity'] == 2000.0
    assert len(broker.get_open_positions()) == 1
    for _ in range(5):
        assert broker.get_account_balance()['equity'] == 2000.0
        assert len(broker.get_open_positions()) == 1
    # Polling stopped once the circuit opened (2 good + 3 failures).
    assert len(broker.session.calls) == 5


def test_alpaca_market_open_false_when_unreachable():
    down = requests.exceptions.ConnectionError('Connection aborted.')
    broker = _alpaca([down] * 5)
    assert broker.is_market_open('SPY') is False
    assert broker.is_market_open('BTC/USD') is True  # crypto is 24/7


# ── weekend history fetching ────────────────────────────────────────────────

def test_history_fetch_skips_closed_markets():
    saturday = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    sunday_morning = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    monday = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    assert history_fetch_allowed('forex', saturday) is False
    assert history_fetch_allowed('metals', sunday_morning) is False
    assert history_fetch_allowed('stocks', saturday) is False
    assert history_fetch_allowed('crypto', saturday) is True
    assert history_fetch_allowed('forex', monday) is True
    assert history_fetch_allowed('stocks', monday) is True

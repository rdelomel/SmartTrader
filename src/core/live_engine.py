"""Live engine for the v2 core.

Trades config/live_strategy.yaml with the same rules as core.backtest:
- Signals are evaluated once per newly closed bar, then executed at the next
  opportunity the market is open (the live equivalent of "next bar open").
- Initial stop = entry -/+ stop_dist; trailing stops ratchet once per closed bar.
- Every entry goes through the RiskGovernor of the broker account it trades in.
The broker is the source of truth for open positions. State survives restarts.
"""

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from ..data.brokers.base_broker import OrderSide, OrderType
from .config_manager import LIVE_PATH, load_space, validate_live_config
from .data import HistoryProvider, latest_closed_bars
from .costs import cost_for
from .risk_governor import OpenPosition, RiskGovernor, TradeProposal, load_limits
from .strategies import generate
from .integrity_sync import full_integrity_pass, close_stale_local_opens

log = logging.getLogger('smarttrader.v2')

BAR_SPAN = {'1d': pd.Timedelta(days=1), '4h': pd.Timedelta(hours=4), '1h': pd.Timedelta(hours=1)}
REFETCH_EVERY = {'1d': pd.Timedelta(minutes=60), '4h': pd.Timedelta(minutes=15), '1h': pd.Timedelta(minutes=5)}
# Long enough that EMA(250) values match the research backtests closely.
LIVE_HISTORY_YEARS = {'1d': 6.0, '4h': 1.9, '1h': 0.5}
BROKER_FOR = {'forex': 'oanda', 'metals': 'oanda', 'crypto': 'alpaca', 'stocks': 'alpaca'}
FOREIGN_POSITION_RISK_PCT = 0.5
MISSING_CHECKS_BEFORE_CLOSED = 2
MAX_ORDER_ATTEMPTS = 3
STATE_PATH = os.path.join('data', 'live_engine_state.json')
EVENT_LOG = os.path.join('data', 'live_engine_events.jsonl')
EQUITY_LOG = os.path.join('data', 'equity_curve.jsonl')
EQUITY_SNAPSHOT_EVERY = pd.Timedelta(minutes=15)
# Take profit comes from ONE place: config/risk_limits.yaml per_trade.take_profit_r,
# the same value walk-forward/backtest use (issue #7 parity). Default 0 = no
# fixed TP, matching the evidence strategies were selected on. The old
# SMARTTRADER_TP_R env override is deliberately ignored: it silently made live
# behaviour differ from every backtest.
TAKE_PROFIT_R = 0.0


def resolve_take_profit_r(limits: Optional[Dict] = None) -> float:
    if os.environ.get('SMARTTRADER_TP_R'):
        log.warning('SMARTTRADER_TP_R is ignored; set per_trade.take_profit_r in '
                    'config/risk_limits.yaml so backtest and live stay identical')
    return float((limits or {}).get('per_trade', {}).get('take_profit_r', 0.0) or 0.0)



def symbol_key(symbol: str) -> str:
    return symbol.upper().replace('/', '').replace('_', '')


@dataclass
class Position:
    symbol: str
    asset_class: str
    broker: str
    strategy: str
    timeframe: str
    params: Dict
    allow_short: bool
    direction: int
    units: float
    entry_price: float
    entry_time: str
    stop: float
    initial_stop_dist: float
    extreme: float
    risk_pct: float
    trade_id: str
    bars_held: int = 0
    missing_checks: int = 0

    def open_risk_pct(self) -> float:
        if self.initial_stop_dist <= 0:
            return self.risk_pct
        at_risk = (self.entry_price - self.stop) * self.direction
        return self.risk_pct * max(0.0, at_risk) / self.initial_stop_dist


@dataclass
class EngineState:
    positions: Dict[str, Dict] = field(default_factory=dict)
    last_bar: Dict[str, str] = field(default_factory=dict)
    last_fetch: Dict[str, str] = field(default_factory=dict)
    pending: Dict[str, Dict] = field(default_factory=dict)
    counters: Dict[str, int] = field(default_factory=dict)
    cooldown_until: Dict[str, str] = field(default_factory=dict)
    # Marketable-limit entries placed but not yet confirmed filled, by symbol.
    # A position is only recorded once the broker confirms a fill (issue #14).
    working_orders: Dict[str, Dict] = field(default_factory=dict)


# ── pure decision logic (mirrors core.backtest step 3) ──────────────────────
def evaluate_bar(strategy: str, params: Dict, allow_short: bool, df: pd.DataFrame,
                 pos: Optional[Position]) -> Optional[Dict]:
    """Decide what to do after the last bar of df closed. Mutates pos (trail, bars_held)."""
    sig = generate(strategy, df, params)
    i = len(df) - 1
    if i < sig.warmup:
        return None
    stop_updated = False
    if pos is not None:
        pos.bars_held += 1
        a = sig.atr[i]
        if sig.trail_atr > 0 and np.isfinite(a):
            if pos.direction > 0:
                pos.extreme = max(pos.extreme, float(df['high'].iloc[i]))
                new_stop = max(pos.stop, pos.extreme - sig.trail_atr * a)
            else:
                pos.extreme = min(pos.extreme, float(df['low'].iloc[i]))
                new_stop = min(pos.stop, pos.extreme + sig.trail_atr * a)
            if new_stop != pos.stop:
                pos.stop = new_stop
                stop_updated = True
        if sig.entry[i] == -pos.direction:
            new_dir = -pos.direction
            if new_dir > 0 or allow_short:
                return {'type': 'reverse', 'direction': new_dir, 'stop_dist': float(sig.stop_dist[i]),
                        'reason': 'reverse signal', 'stop_updated': stop_updated}
            return {'type': 'exit', 'reason': 'opposite signal', 'stop_updated': stop_updated}
        if sig.max_bars and pos.bars_held >= sig.max_bars:
            return {'type': 'exit', 'reason': 'time stop', 'stop_updated': stop_updated}
        if (pos.direction > 0 and sig.exit_long[i]) or (pos.direction < 0 and sig.exit_short[i]):
            return {'type': 'exit', 'reason': 'exit signal', 'stop_updated': stop_updated}
        return {'type': 'hold', 'stop_updated': stop_updated} if stop_updated else None
    d = int(sig.entry[i])
    sd = float(sig.stop_dist[i])
    if d != 0 and (d > 0 or allow_short) and np.isfinite(sd) and sd > 0:
        return {'type': 'enter', 'direction': d, 'stop_dist': sd, 'reason': 'entry signal'}
    return None


def order_units(symbol: str, asset_class: str, notional_usd: float, price: float) -> float:
    if price <= 0 or notional_usd <= 0:
        return 0.0
    if asset_class in ('forex', 'metals'):
        base, quote = symbol.upper().replace('/', '_').split('_')
        if quote == 'USD':
            return float(math.floor(notional_usd / price))
        if base == 'USD':
            return float(math.floor(notional_usd))
        return 0.0
    if asset_class == 'stocks':
        return float(math.floor(notional_usd / price))
    return math.floor(notional_usd / price * 1e6) / 1e6


def pnl_usd(symbol: str, asset_class: str, direction: int, units: float, entry: float, exit_px: float) -> float:
    raw = direction * units * (exit_px - entry)
    if asset_class in ('forex', 'metals'):
        base, quote = symbol.upper().replace('/', '_').split('_')
        if quote != 'USD' and base == 'USD' and exit_px > 0:
            return raw / exit_px
    return raw


def market_open(asset_class: str, brokers: Dict, now: datetime) -> bool:
    if asset_class == 'crypto':
        return True
    if asset_class == 'stocks':
        broker = brokers.get('alpaca')
        return bool(broker and broker.is_market_open('SPY'))
    wd, h = now.weekday(), now.hour  # OANDA: closed ~Fri 21:00 to Sun 22:00 UTC
    return not (wd == 5 or (wd == 4 and h >= 21) or (wd == 6 and h < 22))


def history_fetch_allowed(asset_class: str, now: datetime) -> bool:
    """Whether refetching bars can possibly yield a new closed bar.

    Weekend refetches of forex/metals/stocks only re-download the same
    Friday bars (and, during a broker outage, generate error spam).
    Crypto trades 24/7. Pure time check: no broker call.
    """
    if asset_class == 'crypto':
        return True
    if asset_class == 'stocks':
        return now.weekday() < 5
    return market_open(asset_class, {}, now)


class LiveEngine:
    def __init__(self, brokers: Dict, storage=None, provider=None, config_path: str = LIVE_PATH,
                 state_path: str = STATE_PATH, event_log: str = EVENT_LOG,
                 limits: Optional[Dict] = None, space: Optional[Dict] = None, governor_dir: str = 'data'):
        self.brokers = brokers
        self.storage = storage
        self.governor_dir = governor_dir
        self.limits = limits or load_limits()
        self.space = space or load_space()
        self.config_path = config_path
        self.state_path = state_path
        self.event_log = event_log
        self.governors = {
            name: RiskGovernor(self.limits, os.path.join(governor_dir, f'governor_state_{name}.json'))
            for name in brokers
        }
        # Portfolio-wide governor (issue #11): one set of caps across ALL
        # brokers, fed total equity. Per-broker governors remain for status
        # only; approval and halts come from this one.
        self.portfolio_governor = RiskGovernor(
            self.limits, os.path.join(governor_dir, 'governor_state_portfolio.json'))
        self.take_profit_r = resolve_take_profit_r(self.limits)
        self._last_broker_positions: Dict[str, Optional[Dict]] = {}
        self._last_stop_reconcile_hour: Optional[str] = None
        self.provider = provider or HistoryProvider(
            cache_dir=os.path.join('data', 'live_history'), max_age_hours=0.05,
            oanda_broker=brokers.get('oanda'),
        )
        self.equity_log = os.path.join(os.path.dirname(event_log) or '.', 'equity_curve.jsonl')
        self._last_equity_snapshot: Optional[datetime] = None
        self.config: Dict = {'strategies': []}
        self._config_mtime: Optional[float] = None
        self.state = self._load_state()

    # ── persistence / logging ────────────────────────────────────────────────
    def _load_state(self) -> EngineState:
        if os.path.exists(self.state_path):
            with open(self.state_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            known = {f for f in EngineState.__dataclass_fields__}
            return EngineState(**{k: v for k, v in data.items() if k in known})
        return EngineState()

    def _save_state(self) -> None:
        os.makedirs(os.path.dirname(self.state_path) or '.', exist_ok=True)
        tmp = self.state_path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(asdict(self.state), f, indent=2, default=str)
        os.replace(tmp, self.state_path)

    def _event(self, kind: str, **data) -> None:
        rec = {'at': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'event': kind, **data}
        log.info('%s %s', kind, data)
        os.makedirs(os.path.dirname(self.event_log) or '.', exist_ok=True)
        with open(self.event_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, default=str) + '\n')

    def add_broker(self, name: str, broker) -> None:
        """Register a broker that connected after startup (shared dict, governor, history provider)."""
        self.brokers[name] = broker
        if name not in self.governors:  # status-only; portfolio governor already covers it
            self.governors[name] = RiskGovernor(
                self.limits, os.path.join(self.governor_dir, f'governor_state_{name}.json'))
        if name == 'oanda':
            self.provider.oanda = broker
        self._event('broker_added', broker=name)

    def _snapshot_equity(self, equities: Dict[str, float], now: datetime) -> None:
        """Append broker equity to an equity-curve log (every 15 min) for drawdown tracking."""
        if not equities:
            return
        last = self._last_equity_snapshot
        if last is not None and now - last < EQUITY_SNAPSHOT_EVERY.to_pytimedelta():
            return
        self._last_equity_snapshot = now
        try:
            os.makedirs(os.path.dirname(self.equity_log) or '.', exist_ok=True)
            with open(self.equity_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'at': now.isoformat(timespec='seconds'), 'equity': equities}) + '\n')
        except OSError:
            log.exception('equity snapshot failed')

    def _count(self, key: str) -> None:
        self.state.counters[key] = self.state.counters.get(key, 0) + 1

    def _reload_config(self) -> None:
        if not os.path.exists(self.config_path):
            if self._config_mtime is not None or not self.config['strategies']:
                self._config_mtime = None
            return
        mtime = os.path.getmtime(self.config_path)
        if mtime == self._config_mtime:
            return
        with open(self.config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        try:
            validate_live_config(cfg, self.space, self.limits)
        except ValueError as e:
            self._event('config_rejected', error=str(e))
            self._config_mtime = mtime
            return
        self.config = cfg
        self._config_mtime = mtime
        self._event('config_loaded', version=cfg.get('version'), strategies=len(cfg.get('strategies', [])))

    def _positions(self) -> Dict[str, Position]:
        return {s: Position(**p) for s, p in self.state.positions.items()}

    def _put(self, pos: Position) -> None:
        self.state.positions[pos.symbol] = asdict(pos)

    # ── main loop step ───────────────────────────────────────────────────────
    def run_once(self, now: Optional[datetime] = None) -> Dict:
        now = now or datetime.now(timezone.utc)
        self._reload_config()

        equities: Dict[str, float] = {}
        for name, broker in self.brokers.items():
            try:
                bal = broker.get_account_balance() or {}
                eq = float(bal.get('equity') or bal.get('balance') or 0.0)
            except Exception as e:
                eq = 0.0
                self._event('equity_error', broker=name, error=str(e))
            if eq <= 0:
                continue
            equities[name] = eq
            self.governors[name].update_equity(eq, now)  # status only

        if equities and 'flatten_all' in self.portfolio_governor.update_equity(sum(equities.values()), now):
            for name in list(equities):
                self._flatten(name, now, self.portfolio_governor.state.halt_reason)

        self._snapshot_equity(equities, now)
        broker_positions = {n: self._broker_positions(n) for n in equities}
        self._last_broker_positions = broker_positions
        self._reconcile(broker_positions, now)
        self._reconcile_broker_stops(now)
        # Close DB opens that disappeared at the broker (manual close on OANDA, etc.)
        try:
            closed = close_stale_local_opens(self.storage, self.brokers, now=now)
            for c in closed:
                self._event("stale_local_closed", **c)
        except Exception as e:
            self._event("stale_close_error", error=str(e))
        self._check_stops(now)
        self._check_working_orders(equities, broker_positions, now)
        self._evaluate_new_bars(now)
        self._execute_pending(equities, broker_positions, now)
        self._save_state()
        return self.status(equities)

    def status(self, equities: Optional[Dict[str, float]] = None) -> Dict:
        return {
            'config_version': self.config.get('version'),
            'strategies': len(self.config.get('strategies', [])),
            'open_positions': list(self.state.positions),
            'pending': {s: a['type'] for s, a in self.state.pending.items()},
            'working_orders': {s: o.get('order_id') for s, o in self.state.working_orders.items()},
            'equity': equities or {},
            'governor': {n: {'halted': g.state.halted, 'reason': g.state.halt_reason,
                             'peak_equity': g.state.peak_equity} for n, g in self.governors.items()},
            'portfolio_governor': {'halted': self.portfolio_governor.state.halted,
                                   'reason': self.portfolio_governor.state.halt_reason,
                                   'peak_equity': self.portfolio_governor.state.peak_equity},
        }

    # ── broker views ─────────────────────────────────────────────────────────
    def _broker_positions(self, name: str) -> Optional[Dict[str, Dict]]:
        try:
            raw = self.brokers[name].get_open_positions()
        except Exception as e:
            self._event('positions_error', broker=name, error=str(e))
            return None
        if raw is None:
            return None
        out = {}
        for p in raw:
            out[symbol_key(p.get('symbol', ''))] = {
                'symbol': p.get('symbol', ''),
                'direction': 1 if str(p.get('side', 'buy')).lower() == 'buy' else -1,
                'units': float(p.get('quantity', 0) or 0),
                'entry_price': float(p.get('entry_price', 0) or 0),
                'stop_loss': p.get('stop_loss'),
                'take_profit': p.get('take_profit'),
                'broker_trade_id': p.get('broker_trade_id') or p.get('trade_id'),
            }
        return out

    def _price(self, pos_or_symbol, broker_name: str) -> float:
        symbol = pos_or_symbol if isinstance(pos_or_symbol, str) else pos_or_symbol.symbol
        try:
            return float(self.brokers[broker_name].get_current_price(symbol) or 0.0)
        except Exception:
            return 0.0

    def _asset_class_of(self, sym_key: str, broker_name: str) -> str:
        for ac, u in self.space['universe'].items():
            if any(symbol_key(s) == sym_key for s in u['symbols']):
                return ac
        if broker_name == 'oanda':
            return 'metals' if sym_key.startswith(('XAU', 'XAG')) else 'forex'
        return 'crypto' if sym_key.endswith('USD') and len(sym_key) <= 7 else 'stocks'

    # ── reconciliation and stops ─────────────────────────────────────────────
    def _reconcile(self, broker_positions: Dict[str, Optional[Dict]], now: datetime) -> None:
        for sym, pos in self._positions().items():
            seen = broker_positions.get(pos.broker)
            if seen is None:
                continue
            if symbol_key(sym) in seen:
                pos.missing_checks = 0
                self._put(pos)
                continue
            pos.missing_checks += 1
            if pos.missing_checks < MISSING_CHECKS_BEFORE_CLOSED:
                self._put(pos)
                continue
            exit_px = self._price(pos, pos.broker) or pos.stop
            self._record_close(pos, exit_px, 'closed at broker', now)

    def _check_stops(self, now: datetime) -> None:
        for sym, pos in self._positions().items():
            price = self._price(pos, pos.broker)
            if price <= 0:
                continue
            hit = price <= pos.stop if pos.direction > 0 else price >= pos.stop
            if hit and market_open(pos.asset_class, self.brokers, now):
                self.state.pending.pop(sym, None)
                self._close(pos, 'stop', now)

    # ── signals ──────────────────────────────────────────────────────────────
    def _evaluate_new_bars(self, now: datetime) -> None:
        now_naive = now.astimezone(timezone.utc).replace(tzinfo=None)
        configured = {e['symbol']: e for e in self.config.get('strategies', [])}
        positions = self._positions()
        work = dict(configured)
        for sym, pos in positions.items():
            if sym not in work:  # removed from config: keep managing exits with stored params
                work[sym] = {'symbol': sym, 'asset_class': pos.asset_class, 'strategy': pos.strategy,
                             'timeframe': pos.timeframe, 'params': pos.params, 'allow_short': pos.allow_short,
                             'risk_pct': pos.risk_pct, 'exit_only': True}

        for sym, entry in work.items():
            tf = entry['timeframe']
            last = self.state.last_bar.get(sym)
            if last and pd.Timestamp(last) + 2 * BAR_SPAN[tf] > now_naive:
                continue
            fetched = self.state.last_fetch.get(sym)
            if fetched and pd.Timestamp(fetched) + REFETCH_EVERY[tf] > now_naive:
                continue
            if not history_fetch_allowed(entry['asset_class'], now):
                continue  # market closed: no new bar exists to fetch
            self.state.last_fetch[sym] = now_naive.isoformat()
            try:
                df = self.provider.load(sym, entry['asset_class'], tf, LIVE_HISTORY_YEARS[tf])
            except Exception as e:
                self._event('data_error', symbol=sym, error=str(e))
                continue
            df = latest_closed_bars(df, tf, now)
            if len(df) < 60:
                continue
            bar = df.index[-1]
            if last and bar <= pd.Timestamp(last):
                continue
            self.state.last_bar[sym] = bar.isoformat()

            pos = positions.get(sym)
            strategy, params, allow_short = entry['strategy'], entry['params'], entry['allow_short']
            if pos is not None:
                strategy, params, allow_short = pos.strategy, pos.params, pos.allow_short
            action = evaluate_bar(strategy, params, allow_short, df, pos)
            if pos is not None:
                self._put(pos)
                if action and action.get('stop_updated'):
                    self._push_broker_stop(pos)
            if action and action['type'] == 'hold':
                action = None
            if action and action['type'] in ('enter', 'reverse'):
                blocked = self._entry_blocked(sym, entry['asset_class'], now)
                if blocked:
                    self._count(f'rejected: {blocked}')
                    self._event('entry_blocked', symbol=sym, reason=blocked)
                    action = None

            if action and action['type'] in ('enter', 'reverse') and (last is None or entry.get('exit_only')):
                # Never act on an entry seen on the first evaluation after start-up (stale) or for
                # symbols no longer in the config.
                action = {'type': 'exit', 'reason': action['reason']} if action['type'] == 'reverse' else None

            existing = self.state.pending.get(sym)
            if action:
                action.update(bar=bar.isoformat(), attempts=0, symbol=sym, asset_class=entry['asset_class'],
                              strategy=entry['strategy'], timeframe=tf, params=entry['params'],
                              allow_short=entry['allow_short'], risk_pct=entry['risk_pct'])
                self.state.pending[sym] = action
                self._count(f'signal_{action["type"]}')
                self._event('signal', symbol=sym, action=action['type'], reason=action['reason'], bar=bar)
            elif existing and existing['type'] == 'enter':
                self.state.pending.pop(sym)  # entry signal went stale without a fill
                self._count('entry_expired')

    # ── entry guards / broker stops ──────────────────────────────────────────
    def _entry_blocked(self, sym: str, asset_class: str, now: datetime) -> Optional[str]:
        until = self.state.cooldown_until.get(sym)
        if until and now < datetime.fromisoformat(until):
            return 'cooldown after stop-out'
        if asset_class in ('forex', 'metals'):
            cutoff = int(self.limits.get('entry_controls', {}).get('fx_no_entry_friday_utc_hour', 18))
            wd, h = now.weekday(), now.hour
            if (wd == 4 and h >= cutoff) or wd == 5 or (wd == 6 and h < 22):
                return 'weekend close filter'
        return None

    def _push_broker_stop(self, pos: Position) -> bool:
        """Push ratcheted stop to the broker. Failures are logged + counted, never silent."""
        broker = self.brokers.get(pos.broker)
        modify = getattr(broker, 'modify_trade_exits', None)
        bp = (self._last_broker_positions.get(pos.broker) or {}).get(symbol_key(pos.symbol)) or {}
        trade_id = bp.get('broker_trade_id')
        if modify is None or not trade_id:
            self._count('broker_stop_unsupported')
            self._event('broker_stop_unsupported', symbol=pos.symbol, broker=pos.broker,
                        stop=pos.stop, note='local stop still enforced by engine')
            log.warning('cannot push broker stop for %s on %s (no modify API/trade id); '
                        'local stop %.5f still enforced', pos.symbol, pos.broker, pos.stop)
            return False
        try:
            ok = bool(modify(trade_id, stop_loss=pos.stop, instrument=pos.symbol))
        except Exception as e:
            ok = False
            self._event('broker_stop_failed', symbol=pos.symbol, error=str(e))
            log.exception('broker stop update failed for %s', pos.symbol)
        if ok:
            self._count('broker_stop_updated')
            self._event('broker_stop_updated', symbol=pos.symbol, stop=pos.stop)
        else:
            self._count('broker_stop_failed')
            self._event('broker_stop_failed', symbol=pos.symbol, stop=pos.stop)
            log.error('broker stop update rejected for %s (stop %.5f)', pos.symbol, pos.stop)
        return ok

    def _reconcile_broker_stops(self, now: datetime) -> None:
        """Hourly: verify broker-side stop exists and matches local; re-push if not."""
        hour_key = now.strftime('%Y-%m-%dT%H')
        if hour_key == self._last_stop_reconcile_hour:
            return
        self._last_stop_reconcile_hour = hour_key
        for pos in self._positions().values():
            bp = (self._last_broker_positions.get(pos.broker) or {}).get(symbol_key(pos.symbol))
            if bp is None:
                continue
            broker_stop = bp.get('stop_loss')
            tol = max(abs(pos.stop) * 1e-4, 1e-5)
            if broker_stop is None or abs(float(broker_stop) - pos.stop) > tol:
                self._event('broker_stop_mismatch', symbol=pos.symbol,
                            local_stop=pos.stop, broker_stop=broker_stop)
                self._push_broker_stop(pos)

    # ── execution ────────────────────────────────────────────────────────────
    def _execute_pending(self, equities: Dict[str, float], broker_positions: Dict, now: datetime) -> None:
        for sym, act in list(self.state.pending.items()):
            ac = act['asset_class']
            broker_name = BROKER_FOR[ac]
            if broker_name not in equities or not market_open(ac, self.brokers, now):
                continue
            positions = self._positions()
            if act['type'] in ('exit', 'reverse') and sym in positions:
                if not self._close(positions[sym], act['reason'], now):
                    act['attempts'] += 1
                    if act['attempts'] >= MAX_ORDER_ATTEMPTS:
                        self._event('exit_failed', symbol=sym)
                    continue
            if act['type'] == 'exit':
                self.state.pending.pop(sym, None)
                continue
            done = self._open(act, equities, broker_positions, now)
            act['attempts'] += 1
            if done or act['attempts'] >= MAX_ORDER_ATTEMPTS:
                self.state.pending.pop(sym, None)

    def _governor_view(self, equities: Dict[str, float],
                       all_broker_positions: Dict[str, Optional[Dict]]) -> List[OpenPosition]:
        """All open positions across brokers, risk as % of TOTAL portfolio equity."""
        total = sum(equities.values()) or 1.0
        view: List[OpenPosition] = []
        managed_keys = set()
        for p in self._positions().values():
            managed_keys.add(symbol_key(p.symbol))
            scale = equities.get(p.broker, 0.0) / total
            view.append(OpenPosition(p.symbol, p.asset_class, p.direction, p.open_risk_pct() * scale))
        for o in self.state.working_orders.values():
            managed_keys.add(symbol_key(o['symbol']))
            scale = equities.get(o['broker'], 0.0) / total
            view.append(OpenPosition(o['symbol'], o['asset_class'], int(o['direction']),
                                     float(o.get('risk_pct', 0.0)) * scale))
        for broker_name, broker_positions in all_broker_positions.items():
            scale = equities.get(broker_name, 0.0) / total
            for key, bp in (broker_positions or {}).items():
                if key not in managed_keys:
                    view.append(OpenPosition(bp['symbol'], self._asset_class_of(key, broker_name),
                                             bp['direction'], FOREIGN_POSITION_RISK_PCT * scale))
        return view

    def _open(self, act: Dict, equities: Dict[str, float],
              all_broker_positions: Dict[str, Optional[Dict]], now: datetime) -> bool:
        sym, ac, d = act['symbol'], act['asset_class'], int(act['direction'])
        broker_name = BROKER_FOR[ac]
        broker = self.brokers[broker_name]
        equity = equities[broker_name]           # this broker's equity (sizing)
        total_equity = sum(equities.values())     # portfolio equity (governor)
        if sym in self.state.working_orders:
            self._count('rejected: limit order already working')
            return True
        blocked = self._entry_blocked(sym, ac, now)
        if blocked:
            self._count(f'rejected: {blocked}')
            self._event('entry_blocked', symbol=sym, reason=blocked)
            return True
        price = self._price(sym, broker_name)
        if price <= 0:
            return False

        # Pre-trade spread check (issue #14): reject if live spread is far
        # wider than the cost model the strategy was backtested with.
        exec_cfg = self.limits.get('execution', {}) or {}
        model_spread_bps = cost_for(ac).spread_bps
        spread_bps = None
        get_quote = getattr(broker, 'get_quote', None)
        if get_quote is not None:
            try:
                quote = get_quote(sym) or {}
                bid, ask = float(quote.get('bid') or 0), float(quote.get('ask') or 0)
                if bid > 0 and ask > bid:
                    spread_bps = (ask - bid) / ((ask + bid) / 2) * 1e4
            except Exception as e:
                self._event('quote_error', symbol=sym, error=str(e))
        if spread_bps is not None and spread_bps > float(exec_cfg.get('max_spread_multiple', 2.0)) * model_spread_bps:
            self._count('rejected: spread too wide')
            self._event('entry_rejected', symbol=sym, reasons=['spread too wide'],
                        spread_bps=round(spread_bps, 2), model_spread_bps=model_spread_bps)
            return True

        stop = price - d * act['stop_dist']
        # Governor sees risk as % of TOTAL portfolio equity (issue #11).
        scale = equity / total_equity if total_equity > 0 else 1.0
        decision = self.portfolio_governor.approve(
            TradeProposal(sym, ac, d, price, stop, act['risk_pct'] * scale),
            self._governor_view(equities, all_broker_positions), total_equity,
        )
        if not decision.approved:
            self._count('rejected: ' + decision.reasons[0])
            self._event('entry_rejected', symbol=sym, reasons=decision.reasons)
            return True
        risk_pct_broker = decision.risk_pct / scale if scale > 0 else decision.risk_pct
        stop_frac = act['stop_dist'] / price
        notional = equity * (risk_pct_broker / 100) / stop_frac if stop_frac > 0 else 0.0
        units = order_units(sym, ac, notional, price)
        if units <= 0:
            self._count('rejected: size rounds to zero')
            return True

        # Always attach broker-side stop (and TP only when take_profit_r > 0,
        # the same value backtests use).
        hard_stop = round(stop, 5)
        hard_tp = None
        if self.take_profit_r > 0 and act['stop_dist'] > 0:
            hard_tp = round(price + d * act['stop_dist'] * self.take_profit_r, 5)
        entry = {
            'symbol': sym, 'asset_class': ac, 'broker': broker_name,
            'strategy': act['strategy'], 'timeframe': act['timeframe'],
            'params': act['params'], 'allow_short': act['allow_short'],
            'direction': d, 'units': units, 'ref_price': price,
            'stop_dist': act['stop_dist'], 'risk_pct': risk_pct_broker,
            'equity': equity, 'model_spread_bps': model_spread_bps,
            'spread_bps': spread_bps, 'notes': decision.reasons,
        }
        order_type = str(exec_cfg.get('order_type', 'marketable_limit')).lower()
        if order_type == 'market':
            return self._place_entry(entry, OrderType.MARKET, None, hard_stop, hard_tp, now)
        # Marketable limit (issue #14): limit price caps adverse slippage vs
        # the pre-trade price at max_slippage_bps. No fill, no position.
        max_slip = float(exec_cfg.get('max_slippage_bps', 25.0))
        limit_price = price * (1 + d * max_slip / 1e4)
        timeout = float(exec_cfg.get('limit_timeout_seconds', 180))
        expires = now + timedelta(seconds=timeout)
        return self._place_entry(entry, OrderType.LIMIT, limit_price, hard_stop, hard_tp,
                                 now, expires_at=expires)

    def _place_entry(self, entry: Dict, order_type: OrderType, limit_price: Optional[float],
                     hard_stop: float, hard_tp: Optional[float], now: datetime,
                     expires_at: Optional[datetime] = None) -> bool:
        broker = self.brokers[entry['broker']]
        sym, d, units = entry['symbol'], int(entry['direction']), entry['units']
        kwargs = {}
        if order_type == OrderType.LIMIT and expires_at is not None:
            # OANDA honours GTD expiry; Alpaca entries are cancelled by the
            # engine at the same deadline (see _check_working_orders).
            kwargs['expires_at'] = expires_at.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        try:
            res = broker.place_order(
                symbol=sym,
                side=OrderSide.BUY if d > 0 else OrderSide.SELL,
                quantity=units,
                order_type=order_type,
                price=limit_price,
                stop_loss=hard_stop,
                take_profit=hard_tp,
                **kwargs,
            )
        except Exception as e:
            res = {'success': False, 'error': str(e)}
        exec_cfg = self.limits.get('execution', {}) or {}
        if (not res or not res.get('success')) and order_type == OrderType.LIMIT \
                and exec_cfg.get('fallback_to_market'):
            self._event('limit_fallback_to_market', symbol=sym,
                        error=(res or {}).get('error'))
            return self._place_entry(entry, OrderType.MARKET, None, hard_stop, hard_tp, now)
        if not res or not res.get('success'):
            return self._order_failed(sym, res)
        status = self._order_status_name(res.get('status'))
        filled = float(res.get('filled_quantity') or 0)
        if not status and not res.get('order_id') and res.get('price'):
            status = 'filled'  # legacy/paper brokers: success+price, no order tracking
        if status == 'filled' or filled >= units:
            fill = float(res.get('price') or 0.0) or entry['ref_price']
            self._record_entry(entry, filled or units, fill, now, order_type)
            return True
        if filled > 0:  # partial fill: cancel remainder, keep what filled
            fill = float(res.get('price') or 0.0) or entry['ref_price']
            self._count('partial_fill')
            self._event('partial_fill', symbol=sym, filled=filled, units=units, price=fill)
            if res.get('order_id'):
                self._safe_cancel(entry['broker'], res['order_id'])
            self._record_entry(entry, filled, fill, now, order_type)
            return True
        if status in ('cancelled', 'rejected'):
            return self._order_failed(sym, res)
        # Working limit order: track it; position recorded only on fill.
        if not res.get('order_id'):
            return self._order_failed(sym, {'error': 'pending order without order_id'})
        self.state.working_orders[sym] = {
            **entry, 'order_id': str(res['order_id']), 'limit_price': limit_price,
            'placed_at': now.isoformat(),
            'expires_at': expires_at.isoformat() if expires_at else None,
        }
        self._count('limit_order_working')
        self._event('limit_order_working', symbol=sym, order_id=str(res['order_id']),
                    units=units, limit_price=limit_price, ref_price=entry['ref_price'],
                    expires_at=expires_at.isoformat() if expires_at else None)
        return True

    @staticmethod
    def _order_status_name(status) -> str:
        value = getattr(status, 'value', status)
        return str(value or '').lower()

    @staticmethod
    def classify_order_error(res: Optional[Dict]) -> str:
        """Reason code for order_failed events (issue #14 instrumentation).

        Historical failures predate this and cannot be classified from the
        repo; future ones carry reason_code in the event log and counters.
        """
        text = ' '.join(str((res or {}).get(k) or '') for k in ('error', 'details')).lower()
        if 'not connected' in text or 'connection' in text:
            return 'not_connected'
        if any(k in text for k in ('insufficient', 'margin', 'buying power', 'funds')):
            return 'insufficient_funds'
        if any(k in text for k in ('market closed', 'not tradeable', 'halted')):
            return 'market_closed'
        if any(k in text for k in ('unsupported', 'invalid', 'price', 'instrument', 'symbol')):
            return 'invalid_order'
        if 'timeout' in text or 'timed out' in text:
            return 'timeout_unknown_state'
        if 'reject' in text:
            return 'broker_rejected'
        return 'unknown'

    def _order_failed(self, sym: str, res: Optional[Dict]) -> bool:
        code = self.classify_order_error(res)
        self._count('order_failed')
        self._count(f'order_failed:{code}')
        self._event('order_failed', symbol=sym, reason_code=code,
                    error=(res or {}).get('error'))
        # Timeout/unknown state may still have filled at the broker; do not
        # retry blindly and risk a duplicate. Reconciliation adopts any
        # broker position; the entry signal can re-fire next bar.
        return code in ('timeout_unknown_state', 'unknown')

    def _safe_cancel(self, broker_name: str, order_id) -> bool:
        try:
            return bool(self.brokers[broker_name].cancel_order(str(order_id)))
        except Exception as e:
            self._event('cancel_failed', broker=broker_name, order_id=str(order_id), error=str(e))
            return False

    def _cancel_working(self, sym: str, reason: str) -> None:
        order = self.state.working_orders.pop(sym, None)
        if order:
            self._safe_cancel(order['broker'], order['order_id'])
            self._count('limit_order_cancelled')
            self._event('limit_order_cancelled', symbol=sym,
                        order_id=order['order_id'], reason=reason)

    def _check_working_orders(self, equities: Dict[str, float],
                              broker_positions: Dict, now: datetime) -> None:
        """Reconcile working marketable-limit entries with the broker.

        Fill (full/partial) -> record position for filled quantity only.
        Expired -> cancel, re-check once, record any fill, else drop.
        Cancelled/rejected -> drop with classified reason. Unknown -> keep
        until expiry; never assume a position exists.
        """
        for sym, order in list(self.state.working_orders.items()):
            broker = self.brokers.get(order['broker'])
            if broker is None:
                continue
            units = float(order['units'])
            status, filled, fill = 'unknown', 0.0, 0.0
            get_status = getattr(broker, 'get_order_status', None)
            if get_status is not None:
                try:
                    res = get_status(order['order_id']) or {}
                    status = self._order_status_name(res.get('status')) or 'unknown'
                    filled = float(res.get('filled_quantity') or 0)
                    fill = float(res.get('price') or 0.0)
                except Exception as e:
                    self._event('order_status_error', symbol=sym, error=str(e))
            if filled <= 0 and status not in ('cancelled', 'rejected'):
                # Broker position is ground truth if status lags.
                bp = (broker_positions.get(order['broker']) or {}).get(symbol_key(sym))
                if bp and int(bp.get('direction', 0)) == int(order['direction']):
                    filled = float(bp.get('units') or 0)
                    fill = float(bp.get('entry_price') or 0.0)
                    if filled > 0:
                        status = 'filled' if filled >= units else 'partially_filled'
            expires = order.get('expires_at')
            expired = bool(expires and now >= datetime.fromisoformat(expires))
            if status == 'filled' or filled >= units:
                self.state.working_orders.pop(sym, None)
                self._record_entry(order, filled or units,
                                   fill or order['ref_price'], now, OrderType.LIMIT)
            elif filled > 0 and (expired or status in ('cancelled', 'rejected')):
                self.state.working_orders.pop(sym, None)
                self._safe_cancel(order['broker'], order['order_id'])
                self._count('partial_fill')
                self._event('partial_fill', symbol=sym, filled=filled, units=units,
                            price=fill or order['ref_price'])
                self._record_entry(order, filled, fill or order['ref_price'],
                                   now, OrderType.LIMIT)
            elif status in ('cancelled', 'rejected'):
                self.state.working_orders.pop(sym, None)
                self._order_failed(sym, {'error': f'limit order {status}'})
            elif expired:
                self._cancel_working(sym, 'limit timeout')
                self._count('limit_order_expired')
                self._event('limit_order_expired', symbol=sym, units=units,
                            limit_price=order.get('limit_price'))
            # else: still working (or status unknown) — wait for next cycle.

    def _record_entry(self, entry: Dict, units: float, fill: float,
                      now: datetime, order_type: OrderType) -> None:
        sym, ac, d = entry['symbol'], entry['asset_class'], int(entry['direction'])
        price = float(entry['ref_price'])
        exec_cfg = self.limits.get('execution', {}) or {}
        # Fill slippage vs pre-trade price, logged against the cost model.
        slippage_bps = d * (fill - price) / price * 1e4 if price > 0 else 0.0
        self._event('fill_slippage', symbol=sym, asset_class=ac,
                    slippage_bps=round(slippage_bps, 2),
                    model_slippage_bps=cost_for(ac).slippage_bps,
                    model_spread_bps=entry.get('model_spread_bps'),
                    spread_bps=(round(entry['spread_bps'], 2)
                                if entry.get('spread_bps') is not None else None),
                    order_type=order_type.value, units=units, fill_price=fill)
        if slippage_bps > float(exec_cfg.get('max_slippage_bps', 25.0)):
            self._count('slippage_alert')
            log.error('fill slippage %.1fbps on %s exceeds max %.1fbps',
                      slippage_bps, sym, float(exec_cfg.get('max_slippage_bps', 25.0)))
        stop = fill - d * entry['stop_dist']
        take_profit = None
        if self.take_profit_r > 0 and entry['stop_dist'] > 0:
            take_profit = fill + d * entry['stop_dist'] * self.take_profit_r
        trade_id = f'v2-{symbol_key(sym)}-{now.strftime("%Y%m%d%H%M%S")}'
        pos = Position(
            symbol=sym, asset_class=ac, broker=entry['broker'], strategy=entry['strategy'],
            timeframe=entry['timeframe'], params=entry['params'],
            allow_short=entry['allow_short'], direction=d, units=units, entry_price=fill,
            entry_time=now.isoformat(), stop=stop, initial_stop_dist=entry['stop_dist'],
            extreme=fill, risk_pct=entry['risk_pct'], trade_id=trade_id,
        )
        self._put(pos)
        self._count('entries')
        self._event('entry', symbol=sym, direction=d, units=units, price=fill, stop=stop,
                    take_profit=take_profit, risk_pct=round(entry['risk_pct'], 3),
                    equity=round(entry['equity'], 2), strategy=entry.get('strategy'),
                    notes=entry.get('notes'))
        if self.storage:
            self.storage.store_trade({
                'trade_id': trade_id, 'symbol': sym, 'side': 'buy' if d > 0 else 'sell',
                'quantity': units, 'entry_price': fill, 'stop_loss': stop,
                'take_profit': take_profit, 'entry_time': now.replace(tzinfo=None),
                'status': 'open', 'strategy': f'v2_{entry["strategy"]}',
            })

    def _close(self, pos: Position, reason: str, now: datetime) -> bool:
        broker = self.brokers.get(pos.broker)
        if broker is None:
            return False
        broker_symbol = pos.symbol.replace('/', '') if pos.broker == 'alpaca' else pos.symbol
        price = self._price(pos, pos.broker)
        ok = broker.close_position(broker_symbol, side=OrderSide.BUY if pos.direction > 0 else OrderSide.SELL)
        if not ok:
            self._count('close_failed')
            self._event('close_failed', symbol=pos.symbol, reason=reason)
            return False
        self._record_close(pos, price or pos.stop, reason, now)
        return True

    def _record_close(self, pos: Position, exit_px: float, reason: str, now: datetime) -> None:
        pnl = pnl_usd(pos.symbol, pos.asset_class, pos.direction, pos.units, pos.entry_price, exit_px)
        notional = pos.units * pos.entry_price
        self.state.positions.pop(pos.symbol, None)
        if reason == 'stop':
            bars = int(self.limits.get('entry_controls', {}).get('cooldown_bars_after_stop', 3))
            if bars > 0:
                until = now + bars * BAR_SPAN.get(pos.timeframe, BAR_SPAN['4h']).to_pytimedelta()
                self.state.cooldown_until[pos.symbol] = until.isoformat()
        self._count(f'exit: {reason}')
        self._event('exit', symbol=pos.symbol, reason=reason, price=exit_px, pnl=round(pnl, 2))
        if self.storage:
            self.storage.update_trade(pos.trade_id, {
                'status': 'closed', 'exit_price': exit_px, 'exit_time': now.replace(tzinfo=None),
                'pnl': pnl, 'pnl_percent': pnl / notional * 100 if notional else 0.0,
            })

    def _flatten(self, broker_name: str, now: datetime, reason: str) -> None:
        self._event('flatten_all', broker=broker_name, reason=reason)
        for pos in [p for p in self._positions().values() if p.broker == broker_name]:
            self._close(pos, 'drawdown halt', now)
        broker = self.brokers[broker_name]
        for bp in (self._broker_positions(broker_name) or {}).values():
            sym = bp['symbol'].replace('/', '') if broker_name == 'alpaca' else bp['symbol']
            broker.close_position(sym)
        for sym, act in list(self.state.pending.items()):
            if BROKER_FOR[act['asset_class']] == broker_name:
                self.state.pending.pop(sym)
        for sym, order in list(self.state.working_orders.items()):
            if order['broker'] == broker_name:
                self._cancel_working(sym, 'flatten')

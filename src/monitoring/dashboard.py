"""FastAPI-based monitoring dashboard"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from typing import Dict, List, Optional
import json
import pathlib
from datetime import datetime
import asyncio
from ..data.brokers.base_broker import OrderSide
from .reporting import TradingReporter
from src.core.integrity_sync import close_stale_local_opens


def _serialize_datetime(obj):
    """Convert datetime objects to ISO strings for JSON serialization"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: _serialize_datetime(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_serialize_datetime(item) for item in obj]
    return obj


def create_dashboard_app(
    storage=None,
    brokers=None,
    initial_equity: Optional[float] = None,
    trading_config: Optional[Dict] = None,
    event_log: str = 'data/live_engine_events.jsonl',
) -> FastAPI:
    """Create FastAPI dashboard application"""
    app = FastAPI(title="SmartTrader Dashboard")
    @app.get("/health")
    async def health():
        return {"status": "ok"}
    
    # Store dashboard data
    dashboard_data = {
        'equity': 10000.0,
        'balance': 10000.0,
        'positions': [],
        'trades': [],
        'performance': {},
        'risk_metrics': {},
        'signals': []
    }
    
    # Store storage and brokers references for API endpoints
    app.storage = storage
    app.brokers = brokers or {}
    app.trading_config = trading_config or {}
    
    # Initialize reporter
    reporter = TradingReporter(storage) if storage else None

    def _normalize_symbol(symbol: Optional[str]) -> str:
        if not symbol:
            return ''
        return str(symbol).replace('_', '/').replace('-', '/').upper()

    def _position_pnl_usd(symbol: Optional[str], side: str, quantity: float, entry: float, current: float) -> float:
        raw = (current - entry) * quantity if side == 'buy' else (entry - current) * quantity
        parts = _normalize_symbol(symbol).split('/')
        # USD-base pairs (USD/JPY, USD/CAD, USD/CHF) accrue P&L in the quote currency.
        if len(parts) == 2 and parts[0] == 'USD' and parts[1] != 'USD' and current > 0:
            return raw / current
        return raw

    def _symbols_match(a: Optional[str], b: Optional[str]) -> bool:
        na = _normalize_symbol(a).replace('/', '')
        nb = _normalize_symbol(b).replace('/', '')
        return bool(na and nb and na == nb)


    def _trading_mode() -> str:
        """PAPER if any connected broker is practice/paper; LIVE only when all funded live."""
        brokers = getattr(app, 'brokers', None) or {}
        if not brokers:
            return 'PAPER'
        paperish = False
        liveish = False
        for b in brokers.values():
            if getattr(b, 'is_paper', None) is True or getattr(b, 'testnet', None) is True:
                paperish = True
            elif getattr(b, 'is_paper', None) is False or getattr(b, 'testnet', None) is False:
                liveish = True
            env = str(getattr(b, 'environment', '') or '').lower()
            if env in ('practice', 'paper', 'testnet', 'demo'):
                paperish = True
            if env == 'live':
                liveish = True
        if paperish:
            return 'PAPER'
        if liveish:
            return 'LIVE'
        return 'PAPER'

    def _collect_broker_open_positions() -> List[Dict]:
        positions: List[Dict] = []
        if not app.brokers:
            return positions
        for broker_name, broker in app.brokers.items():
            try:
                for pos in broker.get_open_positions() or []:
                    positions.append({
                        'broker': broker_name,
                        'symbol': _normalize_symbol(pos.get('symbol', '')),
                        'side': str(pos.get('side', 'buy')).lower(),
                        'stop_loss': pos.get('stop_loss'),
                        'take_profit': pos.get('take_profit'),
                        'broker_trade_id': pos.get('broker_trade_id'),
                        'raw': pos
                    })
            except Exception as e:
                print(f"Error collecting positions from broker {broker_name}: {e}")
        return positions

    def _build_trusted_dashboard_snapshot() -> Dict:
        """Build a broker-reconciled, reporting-backed dashboard snapshot."""
        # Manual closes on OANDA must flip local opens → closed so Total Trades updates
        try:
            if app.storage and app.brokers:
                close_stale_local_opens(app.storage, app.brokers)
        except Exception as e:
            print(f"stale open close on snapshot: {e}")

        def _normalize_trade(trade: Dict) -> Dict:
            quantity = trade.get('quantity') or trade.get('filled_qty') or 0.0
            entry_price = trade.get('entry_price') or trade.get('price') or 0.0
            exit_price = trade.get('exit_price') or trade.get('price') or entry_price
            status = (trade.get('status') or '').lower()
            display_price = exit_price if status == 'closed' else entry_price
            strategy = str(trade.get('strategy') or 'unknown')
            is_sync = '_sync' in strategy.lower()
            return {
                'trade_id': trade.get('trade_id') or trade.get('order_id') or '',
                'symbol': trade.get('symbol', ''),
                'side': trade.get('side', ''),
                'quantity': float(quantity or 0.0),
                'price': float(display_price or 0.0),
                'pnl': float(trade.get('pnl', 0.0) or 0.0),
                'time': trade.get('exit_time') or trade.get('entry_time') or datetime.now().isoformat(),
                'status': status,
                'entry_price': float(entry_price or 0.0),
                'exit_price': float(exit_price or 0.0),
                'entry_time': trade.get('entry_time'),
                'exit_time': trade.get('exit_time'),
                'stop_loss': trade.get('stop_loss'),
                'take_profit': trade.get('take_profit'),
                'fees': float(trade.get('fees', 0.0) or 0.0),
                'strategy': strategy,
                'source': 'synced' if is_sync else 'agent',
                'is_sync': is_sync,
            }

        all_trades = app.storage.get_all_trades(limit=1000) if (app.storage and hasattr(app.storage, 'get_all_trades')) else []
        local_open = app.storage.get_open_trades() if (app.storage and hasattr(app.storage, 'get_open_trades')) else []
        closed_trades = [t for t in all_trades if t.get('status') == 'closed']
        broker_open = _collect_broker_open_positions()

        # Refresh balance from brokers if possible; fallback to cached value.
        total_balance = 0.0
        if app.brokers:
            for broker in app.brokers.values():
                try:
                    balance_info = broker.get_account_balance()
                    total_balance += float(balance_info.get('equity', 0.0) or balance_info.get('portfolio_value', 0.0) or balance_info.get('balance', 0.0))
                except Exception:
                    pass
        if total_balance <= 0:
            total_balance = float(dashboard_data.get('balance', 0.0) or 0.0)

        # Build broker-verified position view from local open trades.
        positions = []
        matched_count = 0
        stale_local = []
        for t in local_open:
            t_symbol = _normalize_symbol(t.get('symbol'))
            t_side = str(t.get('side', 'buy')).lower()
            broker_match = next(
                (p for p in broker_open if _symbols_match(p.get('symbol'), t_symbol) and p.get('side') == t_side),
                None
            )
            verified = broker_match is not None
            if verified:
                matched_count += 1
            else:
                stale_local.append({'trade_id': t.get('trade_id'), 'symbol': t.get('symbol'), 'side': t.get('side')})

            entry_price = float(t.get('entry_price', 0.0) or 0.0)
            current_price = entry_price
            pnl = float(t.get('pnl', 0.0) or 0.0)

            if broker_match:
                raw = broker_match.get('raw', {})
                # Prefer broker's entry price (more accurate - OANDA averagePrice)
                broker_entry = float(raw.get('entry_price', raw.get('averagePrice', entry_price)) or entry_price)
                if broker_entry > 0:
                    entry_price = broker_entry
                # Use broker's current/market price
                broker_current = float(raw.get('current_price', raw.get('market_price', 0)) or 0)
                if broker_current > 0:
                    current_price = broker_current
                # Use broker's unrealized P&L directly (most accurate - includes spread/swap)
                broker_pnl = raw.get('unrealized_pnl')
                if broker_pnl is not None:
                    pnl = float(broker_pnl)
                elif entry_price > 0 and current_price > 0:
                    quantity = float(t.get('quantity', 0.0) or 0.0)
                    pnl = _position_pnl_usd(t.get('symbol'), t_side, quantity, entry_price, current_price)
            else:
                # Phantom / unmatched: still fetch live mid for display (don't freeze at entry)
                for broker in (app.brokers or {}).values():
                    try:
                        if hasattr(broker, 'get_current_price'):
                            px = float(broker.get_current_price(t.get('symbol')) or 0)
                            if px > 0:
                                current_price = px
                                break
                    except Exception:
                        continue
                quantity = float(t.get('quantity', 0.0) or 0.0)
                if entry_price > 0 and current_price > 0 and quantity:
                    pnl = _position_pnl_usd(t.get('symbol'), t_side, quantity, entry_price, current_price)

            quantity = float(t.get('quantity', 0.0) or 0.0)

            positions.append({
                'trade_id': t.get('trade_id'),
                'symbol': t.get('symbol'),
                'side': t.get('side', 'buy'),
                'quantity': quantity,
                'entry_price': entry_price,
                'current_price': current_price,
                'stop_loss': (
                    (broker_match or {}).get('stop_loss')
                    or (broker_match or {}).get('raw', {}).get('stop_loss')
                    or t.get('stop_loss')
                ),
                'take_profit': (
                    (broker_match or {}).get('take_profit')
                    or (broker_match or {}).get('raw', {}).get('take_profit')
                    or t.get('take_profit')
                ),
                'pnl': pnl,
                'strategy': t.get('strategy', 'smarttrader'),
                'verified_at_broker': verified,
                'broker': broker_match.get('broker') if broker_match else None
            })

        broker_only = []
        for p in broker_open:
            exists = any(_symbols_match(t.get('symbol'), p.get('symbol')) and str(t.get('side', 'buy')).lower() == p.get('side') for t in local_open)
            if not exists:
                broker_only.append({'broker': p.get('broker'), 'symbol': p.get('symbol'), 'side': p.get('side')})

        # Keep the reporter's equity-curve base reconciled with live balance:
        # initial = current total balance - realised agent P&L.
        if reporter is not None and total_balance > 0:
            _agent_realized = sum((t.get('pnl', 0) or 0) for t in closed_trades
                                  if '_sync' not in str(t.get('strategy') or '').lower())
            _derived = total_balance - _agent_realized
            if _derived > 0:
                reporter.initial_equity = _derived
        report_data = reporter.generate_report() if reporter else None
        general = report_data.get('general', {}) if report_data else {}
        advanced = report_data.get('advanced', {}) if report_data else {}
        periods = report_data.get('periods', {}) if report_data else {}
        monthly = report_data.get('monthly_analytics', []) if report_data else []
        equity_curve = report_data.get('equity_curve', []) if report_data else []

        # Prefer agent trades in Recent Trades. Hide broker *_sync history unless configured.
        # Open rows belong in Open Positions only — Recent Trades is closed fills.
        show_synced = bool(
            (app.trading_config.get('broker_sync', {}) or {}).get('show_synced_trades_on_dashboard', False)
        )
        agent_trades = [
            t for t in all_trades
            if '_sync' not in str(t.get('strategy') or '').lower()
            and str(t.get('status') or '').lower() == 'closed'
        ]
        sync_trades = [
            t for t in all_trades
            if '_sync' in str(t.get('strategy') or '').lower()
            and str(t.get('status') or '').lower() == 'closed'
        ]
        if show_synced:
            ui_trades = sorted(
                agent_trades,
                key=lambda x: x.get('exit_time') or x.get('entry_time') or '',
                reverse=True,
            ) + sorted(
                sync_trades,
                key=lambda x: x.get('exit_time') or x.get('entry_time') or '',
                reverse=True,
            )
        else:
            ui_trades = sorted(
                agent_trades,
                key=lambda x: x.get('exit_time') or x.get('entry_time') or '',
                reverse=True,
            )
        normalized_recent_trades = [_normalize_trade(t) for t in ui_trades[:50]]

        # Count every agent close (including ~breakeven). Do not drop tiny P&L — that
        # kept Total Trades stuck when manual broker closes were recorded near zero.
        agent_closed = [
            t for t in closed_trades
            if '_sync' not in str(t.get('strategy') or '').lower()
        ]
        fallback_net = sum((t.get('pnl', 0) or 0) for t in agent_closed)
        fallback_wins = sum(1 for t in agent_closed if (t.get('pnl') or 0) > 0)
        fallback_wr = (fallback_wins / len(agent_closed) * 100.0) if agent_closed else 0.0

        realized_pnl = float(general.get('net_profit', fallback_net) or 0.0)
        unrealized_pnl = float(sum((p.get('pnl', 0) or 0) for p in positions) or 0.0)
        equity = total_balance + unrealized_pnl
        # Derive initial equity by reversing realized P&L from current balance
        # (avoids reset-on-restart bug; works without a separate stored starting balance)
        _derived_initial = total_balance - realized_pnl
        initial_eq = float(_derived_initial if _derived_initial > 1000.0 else
                           ((reporter.initial_equity if reporter else 0) or total_balance or 10000.0))
        total_return = ((equity - initial_eq) / initial_eq * 100) if initial_eq > 0 else 0.0

        peak_equity = max([point.get('equity', 0.0) for point in equity_curve], default=initial_eq)
        current_drawdown = max(0.0, min(100.0, ((peak_equity - equity) / peak_equity * 100))) if peak_equity > 0 else 0.0

        local_open_count = len(local_open)
        broker_open_count = len(broker_open)
        stale_local_count = len(stale_local)
        broker_only_count = len(broker_only)
        mismatch_total = stale_local_count + broker_only_count
        denom = max(local_open_count + broker_open_count, 1)
        integrity_score = max(0.0, 100.0 - (mismatch_total / denom) * 100.0)

        return {
            'equity': float(equity),
            'balance': float(total_balance),
            'positions': positions,
            'trades': normalized_recent_trades,
            'sync_trade_count': len(sync_trades),
            'agent_trade_count': len(agent_trades),
            'performance': {
                'total_return': float(total_return),
                'realized_pnl': float(realized_pnl),
                'unrealized_pnl': float(unrealized_pnl),
                'trading_mode': _trading_mode(),
                'total_trades': int(max(int(general.get('total_trades') or 0), len(agent_closed))),
                'win_rate': float(general.get('win_rate', fallback_wr) or 0.0),
                'loss_rate': float(general.get('loss_rate', (100.0 - fallback_wr) if agent_closed else 0.0) or 0.0),
                'sharpe_ratio': float(advanced.get('sharpe_ratio', 0.0) or 0.0),
                'sortino_ratio': float(advanced.get('sortino_ratio', 0.0) or 0.0),
                'profit_factor': float(general.get('profit_factor', 0.0) or 0.0),
                'expectancy': float(advanced.get('expectancy', 0.0) or 0.0),
                'average_trade': float(advanced.get('average_trade', 0.0) or 0.0),
                'initial_equity': float(initial_eq)
            },
            'risk_metrics': {
                'drawdown_percent': float(current_drawdown),
                'peak_equity': float(peak_equity),
                'current_equity': float(equity),
                'max_drawdown_percent': float(advanced.get('max_drawdown', 0.0) or 0.0),
                'standard_deviation': float(advanced.get('standard_deviation', 0.0) or 0.0)
            },
            'data_quality': {
                'integrity_score': float(integrity_score),
                'matched_open_trades': int(matched_count),
                'local_open_count': int(local_open_count),
                'broker_open_count': int(broker_open_count),
                'stale_local_count': int(stale_local_count),
                'broker_only_count': int(broker_only_count),
                'stale_local_trades': stale_local,
                'broker_only_positions': broker_only,
                'last_reconciled_at': datetime.now().isoformat()
            },
            'last_trade_at': (report_data or {}).get('last_trade_at'),
            'data_stale': bool((report_data or {}).get('last_trade_at') and
                               (datetime.now() - datetime.fromisoformat(
                                   str(report_data['last_trade_at']).replace('Z', '+00:00')).replace(tzinfo=None)).days >= 1),
            'report': {
                'general': general,
                'periods': periods,
                'advanced': advanced,
                'equity_curve': equity_curve[-300:],
                'monthly_analytics': monthly[-36:]
            }
        }

    
    @app.get("/")
    async def get_dashboard():
        """Serve unified dashboard HTML with tabs"""
        try:
            # Try to load initial data from database if dashboard is empty
            if (dashboard_data.get('equity', 0) == 10000.0 and
                dashboard_data.get('balance', 0) == 10000.0 and
                len(dashboard_data.get('positions', [])) == 0 and
                storage):
                try:
                    open_trades = storage.get_open_trades()
                    if open_trades or (hasattr(storage, 'get_all_trades') and storage.get_all_trades(limit=1)):
                        pass
                except Exception:
                    pass

            report_data = None
            if reporter:
                try:
                    report_data = reporter.generate_report()
                except Exception:
                    report_data = None

            html = _generate_unified_dashboard_html(report_data)
            return HTMLResponse(content=html)
        except Exception as e:
            # Never break root dashboard endpoint; render minimal fallback instead.
            fallback_html = f"""
            <html><body style='font-family:Arial;padding:20px'>
              <h1>SmartTrader Dashboard</h1>
              <p>Dashboard rendering fallback active.</p>
              <p>Error: {str(e)}</p>
            </body></html>
            """
            return HTMLResponse(content=fallback_html, status_code=200)
    
    @app.get("/dashboard-old")
    async def get_old_dashboard():
        """Legacy dashboard endpoint (for backward compatibility)"""
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>SmartTrader Dashboard</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
                .container { max-width: 1200px; margin: 0 auto; }
                .card { background: white; padding: 20px; margin: 10px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
                .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; }
                .metric { text-align: center; }
                .metric-value { font-size: 24px; font-weight: bold; color: #333; }
                .metric-label { font-size: 12px; color: #666; margin-top: 5px; }
                .positive { color: #28a745; }
                .negative { color: #dc3545; }
                table { width: 100%; border-collapse: collapse; }
                th, td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
                th { background: #f8f9fa; }
                .btn-close { background: #dc3545; color: white; border: none; padding: 5px 10px; border-radius: 4px; cursor: pointer; }
                .btn-close:hover { background: #c82333; }
                .btn-close:disabled { background: #ccc; cursor: not-allowed; }
            
/* ============================================================
   MOBILE-RESPONSIVE  (injected)
   ============================================================ */

/* — Topbar — */
@media(max-width:600px){{
  .topbar{{padding:0 12px;height:50px;gap:8px}}
  .logo{{font-size:14px}}
  .logo-glyph{{width:26px;height:26px;font-size:13px}}
  #lastUpdate{{display:none}}
  .btn-sm{{padding:4px 10px;font-size:11px}}
  .live-pill.paper{{background:rgba(234,179,8,.15);border-color:rgba(234,179,8,.4);color:#eab308}}
.live-pill.paper .live-dot{{background:#eab308;box-shadow:0 0 8px #eab308}}
.live-pill{{padding:2px 7px;font-size:10px}}
}}

/* — Main padding — */
@media(max-width:640px){{
  .main{{padding:12px 10px}}
}}

/* — Tab nav: scrollable row, no wrap — */
.tab-nav{{overflow-x:auto;-webkit-overflow-scrolling:touch;white-space:nowrap}}
@media(max-width:600px){{
  .tab-nav{{width:100%;border-radius:8px}}
  .tab-btn{{padding:6px 14px;font-size:12px}}
}}

/* — Metric cards — */
@media(max-width:640px){{
  .mc{{padding:10px 12px}}
  .mc-val{{font-size:17px}}
  .mc-lbl{{font-size:9px}}
}}
@media(max-width:360px){{
  .mrow{{grid-template-columns:1fr}}
}}

/* — Cards — */
@media(max-width:640px){{
  .card{{padding:14px 12px;margin-bottom:14px}}
  .card-hdr{{margin-bottom:12px;font-size:11px}}
}}

/* — Tables: always scrollable, minimum widths keep columns readable — */
.tbl-wrap{{
  overflow-x:auto;
  -webkit-overflow-scrolling:touch;
  /* fade-right hint so user knows it scrolls */
  background:
    linear-gradient(to right,var(--surface) 0%,transparent 5%),
    linear-gradient(to left, var(--surface) 0%,transparent 5%)
    right center / 40px 100% no-repeat;
}}
/* min widths prevent column crush */
#posBody ~ * , .card .tbl-wrap table{{min-width:540px}}
@media(max-width:768px){{
  table{{font-size:12px}}
  thead th{{padding:7px 10px;font-size:9px}}
  tbody td{{padding:8px 10px}}
  /* hide less-critical columns in positions table on mobile */
  .pos-col-qty{{display:none}}
  .pos-col-tp{{display:none}}
  /* hide less-critical columns in trades table on mobile */
  .trd-col-qty{{display:none}}
}}

/* — Reports grid: 2 col on mobile, 1 col on very small — */
@media(max-width:480px){{
  .rpt-grid{{grid-template-columns:1fr 1fr}}
}}
@media(max-width:360px){{
  .rpt-grid{{grid-template-columns:1fr}}
}}

/* — Charts: shorter on mobile — */
@media(max-width:640px){{
  .chart-wrap{{height:160px}}
  .chart-wrap2{{height:190px}}
}}

/* — Close position button: full width touch target on mobile — */
@media(max-width:640px){{
  .btn-close-pos{{padding:6px 10px;font-size:11px}}
}}

/* — Safe area for notched phones — */
@media(max-width:640px){{
  .main{{padding-bottom:max(12px,env(safe-area-inset-bottom))}}
}}
</style>
        </head>
        <body>
            <div class="container">
                <h1>SmartTrader Dashboard</h1>
                
                <div class="card">
                    <h2>Performance Metrics</h2>
                    <div class="metrics" id="metrics"></div>
                </div>
                
                <div class="card">
                    <h2>Open Positions</h2>
                    <table id="positions">
                        <thead>
                            <tr>
                                <th>Symbol</th>
                                <th>Side</th>
                                <th>Quantity</th>
                                <th>Entry Price</th>
                                <th>Current Price</th>
                                <th>Stop Loss</th>
                                <th>Take Profit</th>
                                <th>P&L</th>
                                <th>Action</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
                
                <div class="card">
                    <h2>Recent Trades</h2>
                    <table id="trades">
                        <thead>
                            <tr>
                                <th>Time</th>
                                <th>Symbol</th>
                                <th>Side</th>
                                <th>Quantity</th>
                                <th>Price</th>
                                <th>P&L</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
                
                <div class="card">
                    <h2>Risk Metrics</h2>
                    <div id="risk-metrics"></div>
                </div>
            </div>
            
            <script>
                const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                const wsHost = window.location.host;
                const ws = new WebSocket(`${wsProtocol}//${wsHost}/ws`);
                
                ws.onmessage = function(event) {
                    const data = JSON.parse(event.data);
                    updateDashboard(data);
                };
                
                async function closePosition(tradeId, symbol, side) {
                    if (!confirm(`Are you sure you want to close/delete this position?\\n\\nSymbol: ${symbol}\\nSide: ${side}\\n\\nIf the position exists in Alpaca/OANDA, it will be closed via API.\\nIf it's a phantom position, it will be deleted from the database.`)) {
                        return;
                    }
                    
                    // Find the button that was clicked
                    const buttons = document.querySelectorAll('.btn-close');
                    let button = null;
                    for (let btn of buttons) {
                        if (btn.getAttribute('onclick').includes(tradeId)) {
                            button = btn;
                            break;
                        }
                    }
                    
                    if (button) {
                        button.disabled = true;
                        button.textContent = 'Processing...';
                    }
                    
                    try {
                        const response = await fetch(`/api/close_position/${tradeId}`, {
                            method: 'POST',
                            headers: {
                                'Content-Type': 'application/json'
                            }
                        });
                        
                        const result = await response.json();
                        
                        if (result.success) {
                            const action = result.method === 'broker_api' ? 'closed' : 'deleted';
                            alert(result.message || `Position ${action} successfully`);
                            // Position will be removed on next dashboard update (within 1 second)
                        } else {
                            alert('Error: ' + (result.error || 'Failed to close/delete position'));
                            if (button) {
                                button.disabled = false;
                                // Restore original button text
                                const originalText = button.getAttribute('title')?.includes('phantom') ? 'Delete' : 'Close';
                                button.textContent = originalText;
                            }
                        }
                    } catch (error) {
                        alert('Error: ' + error.message);
                        if (button) {
                            button.disabled = false;
                            // Restore original button text
                            const originalText = button.getAttribute('title')?.includes('phantom') ? 'Delete' : 'Close';
                            button.textContent = originalText;
                        }
                    }
                }
                
                function updateDashboard(data) {
                    // Update metrics
                    const metricsDiv = document.getElementById('metrics');
                    metricsDiv.innerHTML = `
                        <div class="metric">
                            <div class="metric-value">$${data.equity.toFixed(2)}</div>
                            <div class="metric-label">Equity</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value">$${data.balance.toFixed(2)}</div>
                            <div class="metric-label">Balance</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value ${data.performance.total_return >= 0 ? 'positive' : 'negative'}">
                                ${data.performance.total_return?.toFixed(2) || 0}%
                            </div>
                            <div class="metric-label">Total Return</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value ${data.performance.realized_pnl >= 0 ? 'positive' : 'negative'}">
                                $${data.performance.realized_pnl?.toFixed(2) || 0}
                            </div>
                            <div class="metric-label">Realized P&L</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value ${data.performance.unrealized_pnl >= 0 ? 'positive' : 'negative'}">
                                $${data.performance.unrealized_pnl?.toFixed(2) || 0}
                            </div>
                            <div class="metric-label">Unrealized P&L</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value">${data.performance.sharpe_ratio?.toFixed(2) || 0}</div>
                            <div class="metric-label">Sharpe Ratio</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value positive">${data.performance.win_rate?.toFixed(1) || 0}%</div>
                            <div class="metric-label">Win Rate</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value negative">${data.performance.loss_rate?.toFixed(1) || 0}%</div>
                            <div class="metric-label">Loss Rate</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value">${data.performance.total_trades || 0}</div>
                            <div class="metric-label">Total Trades</div>
                        </div>
                    `;
                    
                    // Update positions
                    const positionsBody = document.querySelector('#positions tbody');
                    positionsBody.innerHTML = data.positions.map(pos => {
                        // Determine if this is a phantom position (local only) or broker position
                        const isPhantom = !pos.strategy || pos.strategy === 'smarttrader' || (pos.strategy && !pos.strategy.includes('_sync') && pos.strategy !== 'unknown');
                        const buttonText = isPhantom ? 'Delete' : 'Close';
                        const buttonTitle = isPhantom ? 'Delete this phantom position (local only)' : 'Close position via broker API';
                        
                        return `
                        <tr>
                            <td>${pos.symbol}</td>
                            <td>${pos.side}</td>
                            <td>${pos.quantity}</td>
                            <td>$${pos.entry_price}</td>
                            <td>$${pos.current_price || pos.entry_price}</td>
                            <td class="${pos.pnl >= 0 ? 'positive' : 'negative'}">$${pos.pnl.toFixed(2)}</td>
                            <td>
                                <button class="btn-close" onclick="closePosition('${pos.trade_id || pos.symbol.replace('/', '_')}', '${pos.symbol}', '${pos.side}')" title="${buttonTitle}">
                                    ${buttonText}
                                </button>
                            </td>
                        </tr>
                    `;
                    }).join('');
                    
                    // Update trades (show closed trades with realized P&L)
                    const tradesBody = document.querySelector('#trades tbody');
                    if (data.trades && data.trades.length > 0) {
                        tradesBody.innerHTML = data.trades.slice(0, 10).map(trade => `
                            <tr>
                                <td>${new Date(trade.time || Date.now()).toLocaleString()}</td>
                                <td>${trade.symbol}</td>
                                <td>${trade.side}</td>
                                <td>${trade.quantity.toFixed(4)}</td>
                                <td>$${trade.price.toFixed(2)}</td>
                                <td class="${trade.pnl >= 0 ? 'positive' : 'negative'}">$${trade.pnl.toFixed(2)}</td>
                            </tr>
                        `).join('');
                    } else {
                        tradesBody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: #999;">No closed trades yet</td></tr>';
                    }
                }
            </script>
        </body>
        </html>
        """
        return HTMLResponse(content=html)
    
    @app.get("/api/status")
    async def get_status():
        """Get current status"""
        return dashboard_data
    
    @app.get("/api/dashboard")
    async def get_dashboard_api():
        """Get trusted dashboard data as JSON, reconciled with broker positions."""
        try:
            # Preserve agent-pushed skip counters across snapshot rebuilds
            prev_skips = dict(dashboard_data.get('skip_counters') or {})
            snapshot = _build_trusted_dashboard_snapshot()
            dashboard_data.update(snapshot)
            if prev_skips and not dashboard_data.get('skip_counters'):
                dashboard_data['skip_counters'] = prev_skips
        except Exception as e:
            print(f"Error loading dashboard data from database: {e}")

        return _serialize_datetime(dashboard_data)

    @app.get("/api/reconcile_open_trades")
    async def reconcile_open_trades():
        """Close local opens missing at broker, then report integrity."""
        if not app.storage:
            return {
                'success': False,
                'error': 'Storage not available',
                'stale_local_trades': [],
                'broker_only_positions': [],
                'closed_stale': [],
            }
        closed = []
        try:
            if app.brokers:
                closed = close_stale_local_opens(app.storage, app.brokers)
        except Exception as e:
            return {"success": False, "error": str(e)}

        snapshot = _build_trusted_dashboard_snapshot()
        dq = snapshot.get('data_quality', {})
        return {
            'success': True,
            'closed_stale_count': len(closed),
            'closed_stale': closed,
            'local_open_count': dq.get('local_open_count', 0),
            'broker_open_count': dq.get('broker_open_count', 0),
            'matched_open_trades': dq.get('matched_open_trades', 0),
            'integrity_score': dq.get('integrity_score', 0.0),
            'stale_local_trades': dq.get('stale_local_trades', []),
            'broker_only_positions': dq.get('broker_only_positions', []),
            'last_reconciled_at': dq.get('last_reconciled_at'),
            'total_trades': (snapshot.get('performance') or {}).get('total_trades'),
        }

    @app.get("/api/report")
    async def get_report_api():
        """Return report payload used by MyFxBook-style analytics tabs."""
        snapshot = _build_trusted_dashboard_snapshot()
        return _serialize_datetime({
            'success': True,
            'report': snapshot.get('report', {}),
            'performance': snapshot.get('performance', {}),
            'risk_metrics': snapshot.get('risk_metrics', {}),
            'data_quality': snapshot.get('data_quality', {})
        })

    @app.post("/api/close_position/{trade_id}")
    async def close_position(trade_id: str):
        """
        Close/delete a position by trade identifier.
        - If position exists in broker (Alpaca/OANDA), close it via API
        - If position is phantom (local only), delete from database
        - If trade_id is missing, supports symbol-based fallback
        """
        if not app.storage:
            return {"success": False, "error": "Storage not available"}

        try:
            open_trades = app.storage.get_open_trades() if hasattr(app.storage, 'get_open_trades') else []
            all_trades = app.storage.get_all_trades(limit=500) if hasattr(app.storage, 'get_all_trades') else []

            trade = None
            normalized_input = _normalize_symbol(trade_id)

            # 1) Primary lookup by trade/order id
            if trade_id:
                trade = next((t for t in open_trades if str(t.get('trade_id', '')) == str(trade_id)), None)
                if not trade:
                    trade = next(
                        (t for t in all_trades if str(t.get('trade_id', '')) == str(trade_id) or str(t.get('order_id', '')) == str(trade_id)),
                        None,
                    )

            # 2) Fallback lookup by symbol when UI had no trade_id
            if not trade and normalized_input:
                symbol_matches = [
                    t for t in open_trades
                    if _symbols_match(t.get('symbol'), normalized_input)
                ]
                if symbol_matches:
                    trade = symbol_matches[0]

            # 3) If still missing, attempt reconciliation and close directly from broker positions by symbol
            if not trade:
                broker_positions = _collect_broker_open_positions()
                symbol_guess = normalized_input if normalized_input else None
                if symbol_guess:
                    broker_match = next((p for p in broker_positions if _symbols_match(p.get('symbol'), symbol_guess)), None)
                    if broker_match:
                        # Build synthetic trade shape so close flow can continue.
                        trade = {
                            'trade_id': trade_id or symbol_guess,
                            'symbol': symbol_guess,
                            'side': broker_match.get('side', 'buy'),
                            'strategy': f"{broker_match.get('broker', '')}_sync"
                        }

            if not trade:
                return {
                    "success": False,
                    "error": "Trade not found",
                    "hint": "Run /api/reconcile_open_trades to inspect local/broker mismatches"
                }

            symbol = trade.get('symbol')
            side = str(trade.get('side', 'buy')).lower()
            strategy = trade.get('strategy') or ''

            # Check if position exists in any broker
            position_found_in_broker = False
            broker_used = None

            if strategy and '_sync' in strategy:
                broker_name = strategy.replace('_sync', '')
                broker = app.brokers.get(broker_name)
                if broker:
                    try:
                        for pos in broker.get_open_positions() or []:
                            if _symbols_match(pos.get('symbol'), symbol) and str(pos.get('side', 'buy')).lower() == side:
                                position_found_in_broker = True
                                broker_used = broker
                                break
                    except Exception as e:
                        print(f"Error checking broker {broker_name} for position: {e}")

            if not position_found_in_broker and app.brokers:
                for broker_name, broker in app.brokers.items():
                    try:
                        for pos in broker.get_open_positions() or []:
                            if _symbols_match(pos.get('symbol'), symbol) and str(pos.get('side', 'buy')).lower() == side:
                                position_found_in_broker = True
                                broker_used = broker
                                break
                        if position_found_in_broker:
                            break
                    except Exception as e:
                        print(f"Error checking broker {broker_name} for position: {e}")
                        continue

            if position_found_in_broker and broker_used:
                try:
                    order_side = OrderSide.BUY if side == 'buy' else OrderSide.SELL
                    closed = broker_used.close_position(symbol, order_side)

                    if closed:
                        try:
                            current_price = broker_used.get_current_price(symbol)
                        except Exception:
                            current_price = trade.get('entry_price', 0)

                        entry_price = float(trade.get('entry_price', 0) or 0)
                        quantity = float(trade.get('quantity', 0) or 0)
                        if side == 'buy':
                            final_pnl = (current_price - entry_price) * quantity
                        else:
                            final_pnl = (entry_price - current_price) * quantity

                        # Update local DB record if known, otherwise best-effort symbol update.
                        target_trade_id = trade.get('trade_id')
                        if target_trade_id:
                            app.storage.update_trade(str(target_trade_id), {
                                'status': 'closed',
                                'exit_price': current_price,
                                'exit_time': datetime.now(),
                                'pnl': final_pnl
                            })

                        return {
                            "success": True,
                            "message": f"Position {symbol} {side} closed successfully via broker API",
                            "method": "broker_api"
                        }

                    return {"success": False, "error": "Failed to close position via broker API"}
                except Exception as e:
                    return {"success": False, "error": f"Error closing position via broker: {str(e)}"}

            # Not at broker -> delete local phantom trade.
            target_trade_id = str(trade.get('trade_id') or trade_id)
            success = app.storage.delete_trade(target_trade_id) if target_trade_id else False
            if success:
                return {
                    "success": True,
                    "message": f"Phantom position {symbol} {side} deleted from local database",
                    "method": "local_delete"
                }
            return {"success": False, "error": "Failed to delete trade"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    @app.post("/api/purge_zero_trades")
    async def purge_zero_trades():
        """Delete all $0-P&L broker-sync imported trades immediately."""
        if not app.storage:
            return {"success": False, "error": "Storage not available"}
        try:
            all_trades = app.storage.get_all_trades(limit=5000)
            to_purge = [
                t for t in all_trades
                if abs(float(t.get('pnl', 0) or 0)) < 0.001
                and (t.get('status') or '').lower() not in ('open', 'pending', 'partial')
            ]
            count = len(to_purge)
            for t in to_purge:
                app.storage.delete_trade(t['trade_id'])
            return {"success": True, "deleted": count, "message": f"Deleted {count} SYNCED $0 trades"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    @app.post("/api/purge_phantom_opens")
    async def purge_phantom_opens():
        """Delete local open trades that are not present at any reachable broker."""
        if not app.storage:
            return {"success": False, "error": "Storage not available"}
        try:
            broker_open = _collect_broker_open_positions()
            # Require at least one broker to respond (empty list is fine = flat account)
            brokers_reachable = bool(app.brokers)
            if not brokers_reachable:
                return {"success": False, "error": "No brokers configured"}
            # Probe: if every get_open_positions failed, _collect returns [] — same as flat.
            # Call each broker once to confirm reachability.
            ok = 0
            for broker in app.brokers.values():
                try:
                    if hasattr(broker, 'get_open_positions'):
                        broker.get_open_positions()
                        ok += 1
                except Exception:
                    continue
            if ok == 0:
                return {"success": False, "error": "Broker position APIs unreachable; not deleting"}

            local_open = app.storage.get_open_trades() or []
            broker_keys = {
                (_normalize_symbol(p.get('symbol')).upper().replace('/', ''), str(p.get('side', 'buy')).lower())
                for p in broker_open
            }
            deleted = []
            for t in local_open:
                key = (
                    _normalize_symbol(t.get('symbol')).upper().replace('/', ''),
                    str(t.get('side', 'buy')).lower(),
                )
                if key in broker_keys:
                    continue
                tid = str(t.get('trade_id') or '')
                if tid and app.storage.delete_trade(tid):
                    deleted.append({'trade_id': tid, 'symbol': t.get('symbol'), 'side': t.get('side')})
            return {
                "success": True,
                "deleted": len(deleted),
                "phantoms": deleted,
                "message": f"Deleted {len(deleted)} phantom open(s)",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    @app.post("/api/purge_all_trades")
    async def purge_all_trades(confirm: str = ""):
        """
        Wipe all trade history for a clean monitoring baseline.
        Requires ?confirm=yes. Does not delete OHLCV/market data.
        Open broker positions may be re-imported on next sync as *_sync.
        """
        if confirm != "yes":
            return {
                "success": False,
                "error": "Pass confirm=yes to wipe all trades (e.g. POST /api/purge_all_trades?confirm=yes)",
            }
        if not app.storage:
            return {"success": False, "error": "Storage not available"}
        try:
            deleted = app.storage.delete_all_trades()
            return {
                "success": True,
                "deleted": deleted,
                "message": f"Deleted {deleted} trades. Dashboard metrics reset; new AGENT fills will accumulate from here.",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for real-time updates"""
        await websocket.accept()
        try:
            while True:
                # Serialize datetime objects before sending
                serialized_data = _serialize_datetime(dashboard_data)
                await websocket.send_json(serialized_data)
                await asyncio.sleep(1)  # Update every second
        except WebSocketDisconnect:
            pass
    
    # Store update function reference
    app.update_dashboard_data = lambda data: dashboard_data.update(data)
    
    # Initialize reporter for reports page
    # Use provided initial_equity or try to get from brokers
    reporter_initial_equity = initial_equity
    if not reporter_initial_equity and storage and brokers:
        try:
            total_balance = 0.0
            for broker in brokers.values():
                try:
                    balance_info = broker.get_account_balance()
                    total_balance += (balance_info.get('equity', 0.0) or balance_info.get('portfolio_value', 0.0) or balance_info.get('balance', 0.0))
                except:
                    pass
            # Initial equity = current balance minus realised agent P&L.
            # Using current balance as "initial" double-counted profits and
            # made the equity curve sit ~one account above the equity card.
            realized = 0.0
            try:
                realized = sum((t.get('pnl', 0) or 0) for t in storage.get_all_trades(limit=10000)
                               if t.get('status') == 'closed'
                               and '_sync' not in str(t.get('strategy') or '').lower())
            except Exception:
                pass
            derived = total_balance - realized
            reporter_initial_equity = derived if derived > 0 else 10000.0
        except:
            reporter_initial_equity = 10000.0
    
    reporter = TradingReporter(storage, reporter_initial_equity) if storage else None
    
    @app.get("/reports")
    async def get_reports():
        """Serve comprehensive trading reports page"""
        if not reporter:
            return HTMLResponse(content="<html><body><h1>Reports not available - storage not initialized</h1></body></html>")
        
        report_data = reporter.generate_report()
        
        # Generate comprehensive HTML report page
        html = _generate_reports_html(report_data)
        return HTMLResponse(content=html)
    
    @app.get("/api/cost_drift")
    async def get_cost_drift(weeks: int = 8):
        """Weekly realised vs modelled execution costs (issue #14)."""
        from src.core.cost_drift import load_events, weekly_cost_drift
        return JSONResponse(weekly_cost_drift(load_events(event_log), weeks=weeks))

    @app.get("/api/reports")
    async def get_reports_api():
        """Get reports data as JSON"""
        if not reporter:
            return JSONResponse({"error": "Reports not available"})
        report_data = reporter.generate_report()
        return JSONResponse(_serialize_datetime(report_data))
    
    return app


def _generate_unified_dashboard_html(report_data: Optional[Dict] = None) -> str:
    """Generate modern dark-themed SmartTrader dashboard"""

    general   = report_data.get('general',           {}) if report_data else {}
    periods   = report_data.get('periods',            {}) if report_data else {}
    advanced  = report_data.get('advanced',           {}) if report_data else {}
    equity_curve  = report_data.get('equity_curve',   []) if report_data else []
    monthly       = report_data.get('monthly_analytics', []) if report_data else []
    monthly_data_json = json.dumps([m for m in monthly if isinstance(m, dict)])
    strategy_leaderboard = report_data.get('strategy_leaderboard', []) if report_data else []

    # Build Strategy Leaderboard table rows (ranked by net profit, most profitable first)
    def _pf_badge(pf):
        if pf >= 1.5:
            return '#10b981'  # green
        if pf >= 1.0:
            return '#f59e0b'  # amber
        return '#ef4444'      # red

    leaderboard_rows = ""
    if strategy_leaderboard:
        for row in strategy_leaderboard:
            pf_display = "∞" if row.get('profit_factor', 0) >= 999 else f"{row.get('profit_factor', 0):.2f}"
            pf_color = _pf_badge(row.get('profit_factor', 0))
            net_color = '#10b981' if row.get('net_profit', 0) >= 0 else '#ef4444'
            leaderboard_rows += f'''
                <tr>
                    <td style="font-weight:600;">{row.get('strategy', 'unknown')}</td>
                    <td>{row.get('total_trades', 0)}</td>
                    <td>{row.get('win_rate', 0):.1f}%</td>
                    <td style="color:{pf_color}; font-weight:600;">{pf_display}</td>
                    <td style="color:{net_color}; font-weight:600;">${row.get('net_profit', 0):,.2f}</td>
                    <td>${row.get('expectancy', 0):,.2f}</td>
                    <td>${row.get('average_win', 0):,.2f}</td>
                    <td>${row.get('average_loss', 0):,.2f}</td>
                </tr>'''
    else:
        leaderboard_rows = '<tr><td colspan="8" style="text-align:center; color:#999; padding:20px;">No resolved trades yet — leaderboard will populate as strategies close positions.</td></tr>'

    equity_labels   = [str(point.get('date',''))[:10] for point in equity_curve[-120:] if isinstance(point, dict)]
    equity_values   = [float(point.get('equity',0.0) or 0.0) for point in equity_curve[-120:] if isinstance(point, dict)]
    drawdown_values = [float(point.get('drawdown',0.0) or 0.0) for point in equity_curve[-120:] if isinstance(point, dict)]
    monthly_labels  = [str(m.get('month','')) for m in monthly if isinstance(m, dict)]
    monthly_gains   = [float(m.get('gain_pct',0.0) or 0.0) for m in monthly if isinstance(m, dict)]

    # Pre-render period stats rows
    def period_row(label, data):
        d = periods.get(data, {})
        wr = d.get('win_rate', 0)
        pnl = d.get('profit', d.get('pnl', d.get('net_profit', 0)))
        trades = d.get('trades', d.get('total_trades', d.get('winning_trades',0) + d.get('losing_trades',0)))
        pf = d.get('profit_factor', 0)
        sign = '+' if pnl >= 0 else ''
        clr = 'pos' if pnl >= 0 else 'neg'
        return (f'<tr id="period-{data}"><td>{label}</td><td>{trades}</td>' f'<td><span class="{clr}">{sign}${pnl:.2f}</span></td>' f'<td>{wr:.1f}%</td><td>{pf:.2f}</td></tr>')

    periods_html = period_row('Today','today') + period_row('This Week','week') + period_row('This Month','month') + period_row('This Year','year') + period_row('All Time','all')

    gnet   = general.get('net_profit', 0)
    gwin   = general.get('win_rate',   0)
    gloss  = general.get('loss_rate',  0)
    gtot   = general.get('total_trades', 0)
    gpf    = general.get('profit_factor', 0)
    gaw    = general.get('average_win',  0)
    gal    = general.get('average_loss', 0)
    glw    = general.get('largest_win',  0)
    gll    = general.get('largest_loss', 0)
    gmdd   = advanced.get('max_drawdown', 0)
    gsharpe= advanced.get('sharpe_ratio', 0)
    gsort  = advanced.get('sortino_ratio', 0)
    gexp   = advanced.get('expectancy', 0)
    gstd   = advanced.get('standard_deviation', 0)

    last_trade_at = (report_data or {}).get('last_trade_at')
    _stale = False
    if last_trade_at:
        try:
            _lt = datetime.fromisoformat(str(last_trade_at).replace('Z', '+00:00')).replace(tzinfo=None)
            _stale = (datetime.now() - _lt).days >= 1
        except ValueError:
            _stale = False
    stale_display = 'flex' if _stale else 'none'
    stale_text = (f'No trades since {str(last_trade_at)[:10]}. Metrics below may be stale '
                  f'— check the engine is running and reporting.' if _stale else '')

    # Holdout status panel (issue #8): read freeze manifest if present;
    # fall back to the recorded freeze date. Never invent live numbers.
    holdout_frozen = '2026-12-16'
    holdout_judge = '2026-12-16'
    try:
        for _cand in (pathlib.Path('config/holdout_manifest.json'),
                      pathlib.Path(__file__).resolve().parents[2] / 'config' / 'holdout_manifest.json'):
            if _cand.exists():
                _man = json.loads(_cand.read_text())
                holdout_frozen = str(_man.get('frozen_at') or holdout_frozen)
                holdout_judge = str(_man.get('judge_from') or holdout_judge)
                break
    except Exception:
        pass

    pnl_class = 'pos' if gnet >= 0 else 'neg'
    pf_class  = 'pos' if gpf  >= 1  else 'neg'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#0b111e">
<title>SmartTrader - Unified Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*,*::before,*::after{{margin:0;padding:0;box-sizing:border-box}}
:root{{
  --bg:#0b111e;
  --bg-grad:#0e1626;
  --surface:#111a2b;
  --surface2:#162136;
  --surface3:#1a2942;
  --border:#22314d;
  --border2:#2d4062;
  --text:#e8edf6;
  --text2:#a7b4c8;
  --text3:#7c8da6;
  --pos:#34d399;
  --neg:#fb7185;
  --warn:#fbbf24;
  --accent:#38bdf8;
  --accent-dim:rgba(56,189,248,.12);
  --radius:14px;
  --radius-sm:10px;
  --shadow:0 10px 30px rgba(2,6,17,.35);
  --shadow-sm:0 4px 14px rgba(2,6,17,.28);
}}
html{{scroll-behavior:smooth}}
body{{font-family:'Inter',system-ui,-apple-system,sans-serif;background:radial-gradient(1200px 600px at 80% -10%,#16263f 0%,var(--bg) 55%);background-color:var(--bg);color:var(--text);min-height:100vh;font-size:14px;line-height:1.55;-webkit-font-smoothing:antialiased}}
a{{color:var(--accent);text-decoration:none}}
a:hover{{text-decoration:underline}}
:focus-visible{{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}}
::selection{{background:rgba(56,189,248,.35)}}

/* = Topbar = */
.topbar{{
  background:rgba(13,20,35,.88);backdrop-filter:blur(10px);
  border-bottom:1px solid var(--border);
  padding:0 28px;height:62px;display:flex;align-items:center;
  justify-content:space-between;position:sticky;top:0;z-index:200;gap:16px;
}}
.logo{{display:flex;align-items:center;gap:11px;font-size:17px;font-weight:700;letter-spacing:-.02em;color:var(--text)}}
.logo small{{display:block;font-size:10px;font-weight:500;letter-spacing:.14em;text-transform:uppercase;color:var(--text3)}}
.logo-glyph{{
  width:34px;height:34px;border-radius:10px;flex-shrink:0;
  background:linear-gradient(140deg,#38bdf8,#2563eb);
  display:flex;align-items:center;justify-content:center;font-size:15px;color:#fff;
  box-shadow:0 6px 16px rgba(37,99,235,.4);
}}
.live-pill{{
  display:inline-flex;align-items:center;gap:7px;
  background:rgba(52,211,153,.1);border:1px solid rgba(52,211,153,.35);
  color:var(--pos);padding:5px 14px;border-radius:999px;
  font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;
}}
.live-pill.paper{{background:rgba(251,191,36,.1);border-color:rgba(251,191,36,.45);color:var(--warn)}}
.live-pill.paper .live-dot{{background:var(--warn);box-shadow:0 0 8px var(--warn)}}
.live-dot{{width:7px;height:7px;background:var(--pos);border-radius:50%;animation:blink 1.8s ease-in-out infinite}}
@keyframes blink{{0%,100%{{opacity:1;transform:scale(1)}}50%{{opacity:.45;transform:scale(.72)}}}}
.topbar-right{{display:flex;align-items:center;gap:14px}}
#lastUpdate{{color:var(--text3);font-size:12px;min-width:130px;text-align:right;font-variant-numeric:tabular-nums}}
.btn-sm{{
  background:var(--surface2);border:1px solid var(--border);color:var(--text2);
  padding:7px 16px;border-radius:8px;cursor:pointer;font-size:12px;font-weight:600;
  font-family:inherit;transition:border-color .15s,color .15s,background .15s;min-height:34px;
}}
.btn-sm:hover{{border-color:var(--border2);color:var(--text);background:var(--surface3)}}

/* = Layout = */
.main{{padding:28px;max-width:1440px;margin:0 auto}}
.page-head{{margin-bottom:20px}}
.page-head h1{{font-size:22px;font-weight:700;letter-spacing:-.02em}}
.page-head p{{color:var(--text2);font-size:13px;margin-top:3px;max-width:720px}}
.section-label{{font-size:11px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--text3);margin:26px 2px 12px;display:flex;align-items:center;gap:10px}}
.section-label::after{{content:'';flex:1;height:1px;background:var(--border)}}
.section-label:first-of-type{{margin-top:4px}}

/* = Tabs = */
.tab-nav{{
  display:flex;gap:3px;background:var(--surface);border:1px solid var(--border);
  border-radius:11px;padding:4px;width:fit-content;margin-bottom:24px;box-shadow:var(--shadow-sm);
}}
.tab-btn{{
  padding:8px 24px;border:none;background:transparent;color:var(--text2);
  font-size:13px;font-weight:600;cursor:pointer;border-radius:8px;
  transition:background .15s,color .15s;font-family:inherit;min-height:36px;
}}
.tab-btn:hover{{color:var(--text)}}
.tab-btn.active{{background:var(--accent-dim);color:var(--accent);box-shadow:inset 0 0 0 1px rgba(56,189,248,.35)}}
.tab-pane{{display:none}}.tab-pane.active{{display:block;animation:fadein .25s ease}}
@keyframes fadein{{from{{opacity:0;transform:translateY(4px)}}to{{opacity:1;transform:none}}}}

/* = Cards = */
.card{{
  background:linear-gradient(180deg,var(--surface2),var(--surface));
  border:1px solid var(--border);border-radius:var(--radius);
  padding:22px 24px;margin-bottom:20px;box-shadow:var(--shadow-sm);
}}
.card-hdr{{
  font-size:12px;font-weight:700;color:var(--text);text-transform:uppercase;
  letter-spacing:.09em;margin-bottom:18px;display:flex;align-items:center;
  justify-content:space-between;gap:12px;flex-wrap:wrap;
}}
.card-hdr span{{font-weight:500;font-size:11px;text-transform:none;letter-spacing:0;color:var(--text3)}}

/* = Metric grid = */
.mrow{{display:grid;grid-template-columns:repeat(6,1fr);gap:14px;margin-bottom:14px}}
@media(max-width:1100px){{.mrow{{grid-template-columns:repeat(3,1fr)}}}}
@media(max-width:640px){{.mrow{{grid-template-columns:repeat(2,1fr)}}}}
.mc{{
  background:linear-gradient(180deg,var(--surface2),var(--surface));
  border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:16px 18px;transition:border-color .2s,transform .15s;cursor:default;
  box-shadow:var(--shadow-sm);
}}
.mc:hover{{border-color:var(--border2);transform:translateY(-1px)}}
.mc.warn-state{{border-color:rgba(251,191,36,.45);background:linear-gradient(180deg,rgba(251,191,36,.07),var(--surface))}}
.mc-lbl{{font-size:10px;font-weight:700;color:var(--text3);text-transform:uppercase;letter-spacing:.11em;margin-bottom:8px}}
.mc-val{{font-size:22px;font-weight:700;letter-spacing:-.01em;font-variant-numeric:tabular-nums;color:var(--text)}}
.mc-sub{{font-size:11px;color:var(--text3);margin-top:4px}}
.pos{{color:var(--pos)!important}}.neg{{color:var(--neg)!important}}.warn{{color:var(--warn)!important}}
.muted{{color:var(--text2)!important}}

/* = Holdout / cost-drift panels = */
.panel-grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px}}
@media(max-width:900px){{.panel-grid{{grid-template-columns:1fr}}}}
.panel-grid .card{{margin-bottom:0}}
.kv{{display:grid;grid-template-columns:auto 1fr;gap:7px 18px;font-size:13px}}
.kv dt{{color:var(--text3);font-weight:500}}
.kv dd{{color:var(--text);font-weight:600;text-align:right;font-variant-numeric:tabular-nums}}
.panel-note{{color:var(--text2);font-size:12px;margin-top:14px;line-height:1.6}}
.status-chip{{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;border-radius:999px;font-size:10px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;background:rgba(251,191,36,.1);border:1px solid rgba(251,191,36,.4);color:var(--warn)}}
.status-chip.ok{{background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.4);color:var(--pos)}}
.drift-row{{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid rgba(34,49,77,.6);font-size:13px;font-variant-numeric:tabular-nums}}
.drift-row:last-child{{border-bottom:none}}
.drift-row .dr-meta{{color:var(--text3);font-size:11px}}

/* = 2-col = */
.grid2{{display:grid;grid-template-columns:2fr 1fr;gap:20px}}
@media(max-width:1024px){{.grid2{{grid-template-columns:1fr}}}}

/* = Tables = */
.tbl-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;border-radius:8px}}
table{{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}}
thead th{{
  padding:10px 14px;text-align:left;font-size:10px;font-weight:700;
  color:var(--text3);text-transform:uppercase;letter-spacing:.09em;
  border-bottom:1px solid var(--border);white-space:nowrap;background:rgba(11,17,30,.35);
}}
thead th:first-child{{border-radius:8px 0 0 0}}
thead th:last-child{{border-radius:0 8px 0 0}}
tbody tr{{border-bottom:1px solid rgba(34,49,77,.55);transition:background .12s}}
tbody tr:hover{{background:rgba(56,189,248,.045)}}
tbody td{{padding:12px 14px;color:var(--text);vertical-align:middle}}
tbody tr:last-child{{border-bottom:none}}
.sym{{font-weight:700;font-size:13px;letter-spacing:.01em}}
.mono{{font-variant-numeric:tabular-nums;font-size:13px}}
.empty-cell{{text-align:center;padding:34px 20px;color:var(--text3)}}

/* Mobile position cards */
#posCards{{display:none;flex-direction:column;gap:10px}}
.pos-card{{
  background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:14px 16px;display:flex;flex-direction:column;gap:12px;
}}
.pos-card-top{{display:flex;align-items:center;justify-content:space-between;gap:10px}}
.pos-card-meta{{display:grid;grid-template-columns:1fr 1fr;gap:9px 12px}}
.pos-card-meta div{{display:flex;flex-direction:column;gap:2px}}
.pos-card-meta .lbl{{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.07em}}
.pos-card-meta .val{{font-size:13px;font-variant-numeric:tabular-nums}}
.pos-card-actions{{display:flex;justify-content:flex-end}}
.pos-card-actions .btn-close-pos{{min-height:42px;padding:9px 16px;font-size:13px;width:100%}}

@media(max-width:720px){{
  #posTableWrap{{display:none}}
  #posCards{{display:flex}}
  .card{{padding:16px}}
  .main{{padding:16px;padding-bottom:max(18px,env(safe-area-inset-bottom))}}
  .topbar{{padding:0 14px;height:56px}}
  .logo small{{display:none}}
  #lastUpdate{{display:none}}
  .chart-wrap{{height:200px;min-height:180px}}
  .chart-wrap2{{height:220px}}
  .grid2{{gap:14px;display:flex;flex-direction:column}}
  .grid2 .card:nth-child(2){{order:-1}}
  .mc-val{{font-size:18px}}
  .mc{{padding:13px 14px}}
  .tab-nav{{width:100%}}
  .tab-btn{{flex:1;text-align:center;padding:9px 10px}}
  .page-head h1{{font-size:19px}}
}}
@media(max-width:400px){{
  .pos-card-meta{{grid-template-columns:1fr}}
  .chart-wrap{{height:180px}}
}}

/* = Badges = */
.badge{{
  display:inline-flex;align-items:center;gap:4px;
  padding:3px 9px;border-radius:999px;font-size:10px;font-weight:700;
  text-transform:uppercase;letter-spacing:.06em;white-space:nowrap;
}}
.badge-buy{{background:rgba(52,211,153,.12);color:var(--pos);border:1px solid rgba(52,211,153,.3)}}
.badge-sell{{background:rgba(251,113,133,.12);color:var(--neg);border:1px solid rgba(251,113,133,.3)}}
.badge-synced{{background:rgba(124,141,166,.14);color:var(--text3);border:1px solid var(--border);font-size:9px}}
.badge-agent{{background:var(--accent-dim);color:var(--accent);border:1px solid rgba(56,189,248,.35);font-size:9px}}
.badge-warn{{background:rgba(251,191,36,.1);color:var(--warn);border:1px solid rgba(251,191,36,.3)}}
.ppos{{color:var(--pos);font-weight:700}}.pneg{{color:var(--neg);font-weight:700}}.pzero{{color:var(--text3)}}

/* = Skip-reason chips = */
#skipBody{{display:flex;flex-wrap:wrap;gap:8px;color:var(--text3);font-size:12px}}
.skip-chip{{background:var(--surface2);border:1px solid var(--border);border-radius:999px;padding:6px 13px;color:var(--text2)}}
.skip-chip strong{{color:var(--text);font-variant-numeric:tabular-nums}}

/* = Close btn = */
.btn-close-pos{{
  background:rgba(251,113,133,.08);border:1px solid rgba(251,113,133,.3);
  color:var(--neg);padding:5px 13px;border-radius:7px;cursor:pointer;
  font-size:11px;font-weight:700;font-family:inherit;transition:background .15s;min-height:30px;
}}
.btn-close-pos:hover{{background:rgba(251,113,133,.17)}}
.btn-close-pos:disabled{{opacity:.35;cursor:not-allowed}}

/* = Chart = */
.chart-wrap{{position:relative;height:240px}}

/* = Banners = */
.info-banner{{
  background:var(--accent-dim);border:1px solid rgba(56,189,248,.3);
  border-radius:var(--radius-sm);padding:13px 16px;font-size:13px;color:var(--text2);
  margin-bottom:18px;display:flex;gap:11px;align-items:flex-start;line-height:1.55;
}}
.info-banner .ib-icon{{color:var(--accent);font-size:15px;flex-shrink:0;margin-top:1px}}
.warn-banner{{background:rgba(251,191,36,.09);border-color:rgba(251,191,36,.45);color:var(--text);box-shadow:var(--shadow-sm)}}
.warn-banner .ib-icon{{color:var(--warn)}}

/* = Reports tab = */
.rpt-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:20px}}
@media(max-width:900px){{.rpt-grid{{grid-template-columns:repeat(2,1fr)}}}}
.rpt-card{{
  background:linear-gradient(180deg,var(--surface2),var(--surface));
  border:1px solid var(--border);border-radius:var(--radius-sm);
  padding:18px 14px;text-align:center;box-shadow:var(--shadow-sm);
}}
.rpt-card .rc-val{{font-size:21px;font-weight:700;margin-bottom:5px;font-variant-numeric:tabular-nums;letter-spacing:-.01em}}
.rpt-card .rc-lbl{{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.1em;font-weight:600}}
.rpt-section{{margin-bottom:20px}}
.rpt-section h3{{font-size:12px;font-weight:700;color:var(--text);text-transform:uppercase;letter-spacing:.09em;margin-bottom:14px;padding-bottom:10px;border-bottom:1px solid var(--border)}}
.chart-wrap2{{position:relative;height:290px}}

/* = Scrollbar = */
::-webkit-scrollbar{{width:6px;height:6px}}
::-webkit-scrollbar-track{{background:transparent}}
::-webkit-scrollbar-thumb{{background:var(--border2);border-radius:3px}}
::-webkit-scrollbar-thumb:hover{{background:var(--text3)}}
@media(prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
</style>
</head>
<body>

<!-- = Top bar = -->
<header class="topbar">
  <div class="logo">
    <div class="logo-glyph" aria-hidden="true">&#9650;</div>
    <div>SmartTrader<small>Automated trading monitor</small></div>
  </div>
  <div class="live-pill" id="mode-pill"><div class="live-dot"></div><span id="mode-label">…</span></div>
  <div class="topbar-right">
    <button class="btn-sm" onclick="refreshData()">&#8635; Refresh</button>
    <span id="lastUpdate">Connecting...</span>
  </div>
</header>

<main class="main">

<div class="page-head">
  <h1>Trading overview</h1>
  <p>Account, performance and risk at a glance. Paper results are forward evidence only from the holdout freeze; stale or thin data is flagged, never hidden.</p>
</div>

<!-- = Tab nav = -->
<div class="tab-nav" role="tablist" aria-label="Dashboard sections">
  <button class="tab-btn active" onclick="switchTab('dashboard',this)">&#128200; Dashboard</button>
  <button class="tab-btn" onclick="switchTab('reports',this)">&#128202; Reports</button>
</div>

<!-- = DASHBOARD TAB = -->
<div id="tab-dashboard" class="tab-pane active">

  <div id="staleBanner" class="info-banner warn-banner" role="alert" style="display:{stale_display}">
    <span class="ib-icon">&#9888;</span>
    <div id="staleBannerText">{stale_text}</div>
  </div>

  <h2 class="section-label">Account</h2>
  <div class="mrow">
    <div class="mc"><div class="mc-lbl">Equity</div><div class="mc-val" id="mEquity">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Balance</div><div class="mc-val" id="mBalance">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Total Return</div><div class="mc-val" id="mTotalReturn">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Realized P&amp;L</div><div class="mc-val" id="mRealizedPnl">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Unrealized P&amp;L</div><div class="mc-val" id="mUnrealizedPnl">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Sharpe Ratio</div><div class="mc-val" id="mSharpe">&mdash;</div></div>
  </div>
  <h2 class="section-label">Performance &amp; risk</h2>
  <div class="mrow">
    <div class="mc" id="mcWin"><div class="mc-lbl">Win Rate</div><div class="mc-val" id="mWinRate">&mdash;</div></div>
    <div class="mc" id="mcLoss"><div class="mc-lbl">Loss Rate</div><div class="mc-val" id="mLossRate">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Total Trades</div><div class="mc-val" id="mTrades">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Profit Factor</div><div class="mc-val" id="mPF">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Expectancy</div><div class="mc-val" id="mExpectancy">&mdash;</div></div>
    <div class="mc"><div class="mc-lbl">Data Integrity</div><div class="mc-val" id="mIntegrity">&mdash;</div></div>
  </div>

  <h2 class="section-label">Evidence &amp; execution</h2>
  <div class="panel-grid">
    <section class="card" aria-labelledby="holdoutTitle">
      <div class="card-hdr"><span id="holdoutTitle">Holdout status</span><span class="status-chip">Insufficient data</span></div>
      <dl class="kv">
        <dt>Frozen</dt><dd>{holdout_frozen}</dd>
        <dt>Judge from</dt><dd>{holdout_judge}</dd>
        <dt>Minimum sample</dt><dd>50 forward trades</dd>
        <dt>Minimum window</dt><dd>3 months</dd>
        <dt>Benchmarks</dt><dd>Cash &amp; SPY</dd>
      </dl>
      <p class="panel-note">Strategy and parameters are frozen. Only post-freeze paper trades count as evidence; no verdict until the sample and window gates are met.</p>
    </section>
    <section class="card" aria-labelledby="driftTitle">
      <div class="card-hdr"><span id="driftTitle">Execution cost drift</span><span>realised vs model</span></div>
      <div id="costDriftBody"><p class="panel-note" style="margin-top:0">Loading execution costs&hellip;</p></div>
    </section>
  </div>

  <h2 class="section-label">Positions &amp; equity</h2>
  <!-- Positions + Chart -->
  <div class="grid2">
    <div class="card">
      <div class="card-hdr">Open Positions <span id="posCount"></span></div>
      <div class="tbl-wrap" id="posTableWrap">
        <table>
          <thead><tr><th>Symbol</th><th>Side</th><th class="pos-col-qty">Qty</th><th>Entry</th><th>Current</th><th>Stop Loss</th><th class="pos-col-tp">Take Profit</th><th>P&amp;L</th><th></th></tr></thead>
          <tbody id="posBody"><tr><td colspan="9" style="text-align:center;padding:28px;color:var(--text3)">Loading...</td></tr></tbody>
        </table>
      </div>
      <div id="posCards"><div style="text-align:center;padding:28px;color:var(--text3)">Loading...</div></div>
    </div>
    <div class="card">
      <div class="card-hdr">Equity Curve</div>
      <div class="chart-wrap"><canvas id="miniChart"></canvas></div>
    </div>
  </div>

  <h2 class="section-label">Activity</h2>
  <!-- Recent Trades -->
  <div class="card">
    <div class="card-hdr">Recent Trades <span>Agent fills only</span></div>
    <div id="importedBanner" class="info-banner" style="display:none">
      <span class="ib-icon">&#8505;</span>
      <div>Broker <strong>SYNCED</strong> history is hidden by default. Metrics use agent trades only. Set <code>broker_sync.show_synced_trades_on_dashboard: true</code> to show imports.</div>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Time</th><th>Symbol</th><th>Side</th><th class="trd-col-qty">Qty</th><th>Price</th><th>P&amp;L</th><th>Source</th></tr></thead>
        <tbody id="tradesBody"><tr><td colspan="7" style="text-align:center;padding:28px;color:var(--text3)">Loading...</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- Why no trades? -->
  <div class="card" id="skipCard">
    <div class="card-hdr">Trade decisions <span>why signals did not become orders</span></div>
    <div id="skipBody">Waiting for agent loop...</div>
  </div>

</div><!-- /dashboard -->

<!-- = REPORTS TAB = -->
<div id="tab-reports" class="tab-pane">

  <!-- Summary metrics -->
  <div class="rpt-grid">
    <div class="rpt-card"><div class="rc-val {pnl_class}">${gnet:,.2f}</div><div class="rc-lbl">Net Profit</div></div>
    <div class="rpt-card"><div class="rc-val pos">{gwin:.1f}%</div><div class="rc-lbl">Win Rate</div></div>
    <div class="rpt-card"><div class="rc-val">{gtot}</div><div class="rc-lbl">Total Trades</div></div>
    <div class="rpt-card"><div class="rc-val {pf_class}">{gpf:.2f}</div><div class="rc-lbl">Profit Factor</div></div>
    <div class="rpt-card"><div class="rc-val neg">{gmdd:.2f}%</div><div class="rc-lbl">Max Drawdown</div></div>
    <div class="rpt-card"><div class="rc-val">{gsharpe:.2f}</div><div class="rc-lbl">Sharpe Ratio</div></div>
    <div class="rpt-card"><div class="rc-val">{gsort:.2f}</div><div class="rc-lbl">Sortino Ratio</div></div>
    <div class="rpt-card"><div class="rc-val">{gstd:.4f}</div><div class="rc-lbl">Std Deviation</div></div>
  </div>

  <!-- Period breakdown -->
  <div class="card rpt-section">
    <h3>Performance by Period</h3>
    <div class="tbl-wrap">
      <table class="rpt-tbl">
        <thead><tr><th>Period</th><th>Trades</th><th>Net P&amp;L</th><th>Win Rate</th><th>Profit Factor</th></tr></thead>
        <tbody>{periods_html}</tbody>
      </table>
    </div>
  </div>

  <!-- Trade stats -->
  <div class="card rpt-section">
    <h3>Trade Statistics</h3>
    <div class="tbl-wrap">
      <table class="rpt-tbl">
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Average Win</td><td class="ppos">${gaw:,.2f}</td></tr>
          <tr><td>Average Loss</td><td class="pneg">${gal:,.2f}</td></tr>
          <tr><td>Largest Win</td><td class="ppos">${glw:,.2f}</td></tr>
          <tr><td>Largest Loss</td><td class="pneg">${gll:,.2f}</td></tr>
          <tr><td>Expectancy</td><td class="{'ppos' if gexp >= 0 else 'pneg'}">${gexp:,.2f}</td></tr>
          <tr><td>Loss Rate</td><td>{gloss:.1f}%</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- Equity chart (full) -->
  <div class="card rpt-section">
    <h3>Equity Curve</h3>
    <div class="chart-wrap2"><canvas id="rptEquityChart"></canvas></div>
  </div>

  <!-- Monthly chart -->
  <div class="card rpt-section">
    <h3>Monthly Returns</h3>
    <div class="chart-wrap2"><canvas id="rptMonthlyChart"></canvas></div>
  </div>

</div><!-- /reports -->
</main>

<script>
// = Globals =
let miniChart=null, rptEquity=null, rptMonthly=null;
const eqLabels = {json.dumps(equity_labels)};
const eqValues = {json.dumps(equity_values)};
const ddValues = {json.dumps(drawdown_values)};
const mthLabels= {json.dumps(monthly_labels)};
const mthGains = {json.dumps(monthly_gains)};
const CS = Chart.defaults; CS.font.family = "'Inter',system-ui,sans-serif";

// = Tab switch =
function switchTab(name, btn) {{
  document.querySelectorAll('.tab-pane').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById('tab-'+name).classList.add('active');
  btn.classList.add('active');
  if (name==='reports') initReportCharts();
}}

// = Formatters =
const fmt$ = n => n==null?'-':(n<0?'-$':'$')+Math.abs(n).toLocaleString('en-US',{{minimumFractionDigits:2,maximumFractionDigits:2}});
const fmtPct = n => n==null?'-':(n>=0?'+':'')+parseFloat(n).toFixed(2)+'%';
const fmtN = (n,d=2) => n==null?'-':parseFloat(n).toFixed(d);
function pClass(n) {{ return n>0.001?'ppos':n<-0.001?'pneg':'pzero'; }}
function mClass(n) {{ return n>0.001?'pos':n<-0.001?'neg':''; }}
function fmtDate(s) {{ if(!s) return '-'; const d=new Date(s); return isNaN(d)?s:d.toLocaleString('en-AU',{{day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit'}}); }}

// = Metric update =
function setM(id,val,cls) {{ const el=document.getElementById(id); if(!el) return; el.textContent=val; el.className='mc-val '+(cls||''); }}

function updateMetrics(data) {{
  const p=data.performance||{{}}, dq=data.data_quality||{{}};
  const eq=data.equity||0, bal=data.balance||0;
  const ret=p.total_return||0, rpnl=p.realized_pnl||0, upnl=p.unrealized_pnl||0;
  const mode=(p.trading_mode||data.trading_mode||'PAPER').toUpperCase();
  const modeEl=document.getElementById('mode-label');
  const pill=document.getElementById('mode-pill');
  if(modeEl) modeEl.textContent=mode;
  if(pill){{
    pill.classList.toggle('paper', mode==='PAPER'||mode==='DEMO');
    pill.classList.toggle('live', mode==='LIVE');
    pill.title=mode==='LIVE'?'Funded live trading':'Practice / paper — no real funds';
  }}

  const sharpe=p.sharpe_ratio||0, wr=p.win_rate||0, lr=p.loss_rate||0;
  const trades=p.total_trades||0, pf=p.profit_factor||0, exp=p.expectancy||0;
  const integ=dq.integrity_score||0;

  setM('mEquity',    fmt$(eq),     mClass(eq-bal));
  setM('mBalance',   fmt$(bal),    '');
  setM('mTotalReturn', fmtPct(ret),  mClass(ret));
  setM('mRealizedPnl', fmt$(rpnl), mClass(rpnl));
  setM('mUnrealizedPnl',fmt$(upnl),mClass(upnl));
  setM('mSharpe',    fmtN(sharpe), sharpe>=1?'pos':sharpe<0?'neg':'');
  setM('mWinRate',   fmtN(wr,1)+'%', wr>=50?'pos':wr>0?'':'muted');
  setM('mLossRate',  fmtN(lr,1)+'%', lr>60?'neg':lr>40?'warn':'');
  setM('mTrades',    trades, '');
  setM('mPF',        fmtN(pf,2),   pf>=1.5?'pos':pf>=1?'':'neg');
  setM('mExpectancy',fmt$(exp),    mClass(exp));
  setM('mIntegrity', fmtN(integ,1)+'%', integ>=90?'pos':integ>=70?'warn':'neg');

  // Flag suspicious 100% loss rate (all imported, no real trades)
  const artifact = lr>=99.9 && wr<0.1;
  document.getElementById('mcLoss').className = 'mc'+(artifact?' warn-state':'');
  if (artifact) document.getElementById('importedBanner').style.display='flex';

  updateStaleBanner(data);
  updateSkipCounters(data.skip_counters||{{}});
}}

function updateStaleBanner(data) {{
  const el=document.getElementById('staleBanner'); if(!el) return;
  if (data.data_stale) {{
    const when=data.last_trade_at?fmtDate(data.last_trade_at):'unknown';
    document.getElementById('staleBannerText').textContent=
      'Stale data: no trades since '+when+'. Metrics below may be stale \u2014 check the engine is running and reporting.';
    el.style.display='flex';
  }} else {{
    el.style.display='none';
  }}
}}

function updateSkipCounters(skips) {{
  const el=document.getElementById('skipBody'); if(!el) return;
  const entries=Object.entries(skips).filter(([,v])=>v>0).sort((a,b)=>b[1]-a[1]);
  if(!entries.length) {{
    el.innerHTML='<span style="color:var(--text3)">No skips recorded yet (agent loop may still be starting).</span>';
    return;
  }}
  el.innerHTML=entries.map(([k,v])=>
    `<span class="skip-chip">${{k}} <strong>${{v}}</strong></span>`
  ).join('');
}}

// = Positions =
function updatePositions(pos) {{
  const tb=document.getElementById('posBody');
  const cards=document.getElementById('posCards');
  const countEl=document.getElementById('posCount');
  if (countEl) countEl.textContent = (pos&&pos.length) ? (pos.length+' open') : '';
  if (!pos||!pos.length) {{
    tb.innerHTML='<tr><td colspan="9" style="text-align:center;padding:32px;color:var(--text3)">No open positions</td></tr>';
    if (cards) cards.innerHTML='<div style="text-align:center;padding:28px;color:var(--text3)">No open positions</div>';
    return;
  }}
  tb.innerHTML=pos.map(p=>{{
    const sym=p.symbol||'-', side=(p.side||'buy').toLowerCase();
    const qty=parseFloat(p.quantity||0).toLocaleString('en-US',{{maximumFractionDigits:4}});
    const entry=p.entry_price?'$'+parseFloat(p.entry_price).toFixed(5):'-';
    const cur=p.current_price?'$'+parseFloat(p.current_price).toFixed(5):'-';
    const sl=p.stop_loss?'$'+parseFloat(p.stop_loss).toFixed(5):'-';
    const tp=p.take_profit?'$'+parseFloat(p.take_profit).toFixed(5):'-';
    const pnl=parseFloat(p.pnl||0), tid=p.trade_id;
    const warn=p.verified_at_broker===false?'&#9888; ':'';
    return `<tr>
      <td><span class="sym">${{warn}}${{sym}}</span></td>
      <td><span class="badge badge-${{side}}">${{side.toUpperCase()}}</span></td>
      <td class="mono">${{qty}}</td>
      <td class="mono">${{entry}}</td>
      <td class="mono">${{cur}}</td>
      <td class="mono" style="color:var(--neg)">${{sl}}</td>
      <td class="mono" style="color:var(--pos)">${{tp}}</td>
      <td class="${{pClass(pnl)}}">${{fmt$(pnl)}}</td>
      <td><button class="btn-close-pos" onclick="closePos('${{tid}}','${{sym}}','${{side}}')">Close</button></td>
    </tr>`;
  }}).join('');
  if (cards) {{
    cards.innerHTML=pos.map(p=>{{
      const sym=p.symbol||'-', side=(p.side||'buy').toLowerCase();
      const qty=parseFloat(p.quantity||0).toLocaleString('en-US',{{maximumFractionDigits:4}});
      const entry=p.entry_price?'$'+parseFloat(p.entry_price).toFixed(4):'-';
      const cur=p.current_price?'$'+parseFloat(p.current_price).toFixed(4):'-';
      const sl=p.stop_loss?'$'+parseFloat(p.stop_loss).toFixed(4):'-';
      const tp=p.take_profit?'$'+parseFloat(p.take_profit).toFixed(4):'-';
      const pnl=parseFloat(p.pnl||0), tid=p.trade_id;
      const warn=p.verified_at_broker===false?'&#9888; ':'';
      return `<div class="pos-card">
        <div class="pos-card-top">
          <div><span class="sym">${{warn}}${{sym}}</span>
            <span class="badge badge-${{side}}" style="margin-left:8px">${{side.toUpperCase()}}</span></div>
          <div class="${{pClass(pnl)}}" style="font-size:16px;font-weight:700">${{fmt$(pnl)}}</div>
        </div>
        <div class="pos-card-meta">
          <div><span class="lbl">Qty</span><span class="val">${{qty}}</span></div>
          <div><span class="lbl">Entry</span><span class="val">${{entry}}</span></div>
          <div><span class="lbl">Current</span><span class="val">${{cur}}</span></div>
          <div><span class="lbl">Stop</span><span class="val" style="color:var(--neg)">${{sl}}</span></div>
          <div><span class="lbl">Take profit</span><span class="val" style="color:var(--pos)">${{tp}}</span></div>
        </div>
        <div class="pos-card-actions">
          <button class="btn-close-pos" onclick="closePos('${{tid}}','${{sym}}','${{side}}')">Close position</button>
        </div>
      </div>`;
    }}).join('');
  }}
}}

// = Trades =
function updateTrades(trades) {{
  const tb=document.getElementById('tradesBody');
  if (!trades||!trades.length) {{ tb.innerHTML='<tr><td colspan="7" style="text-align:center;padding:32px;color:var(--text3)">No trades recorded</td></tr>'; return; }}
  let hasSync=false;
  tb.innerHTML=trades.map(t=>{{
    const sym=t.symbol||'-', side=(t.side||'buy').toLowerCase();
    const qty=parseFloat(t.quantity||0).toLocaleString('en-US',{{maximumFractionDigits:4}});
    const price=t.price?'$'+parseFloat(t.price).toFixed(2):'-';
    const pnl=parseFloat(t.pnl||0);
    const ts=fmtDate(t.exit_time||t.entry_time||t.time||t.timestamp);
    const strat=(t.strategy||'').toLowerCase();
    const synced = t.is_sync === true || t.source === 'synced' || strat.includes('_sync');
    if(synced) hasSync=true;
    const srcBadge = synced
      ? '<span class="badge badge-synced">SYNCED</span>'
      : '<span class="badge badge-agent">AGENT</span>';
    return `<tr>
      <td style="color:var(--text3);font-size:12px">${{ts}}</td>
      <td><span class="sym">${{sym}}</span></td>
      <td><span class="badge badge-${{side}}">${{side.toUpperCase()}}</span></td>
      <td class="mono">${{qty}}</td>
      <td class="mono">${{price}}</td>
      <td class="${{pClass(pnl)}}">${{fmt$(pnl)}}</td>
      <td>${{srcBadge}}<div style="color:var(--text3);font-size:11px">${{t.strategy||''}}</div></td>
    </tr>`;
  }}).join('');
  if(hasSync) document.getElementById('importedBanner').style.display='flex';
}}

// = Mini equity chart =
function initMiniChart(labels, values) {{
  const ctx=document.getElementById('miniChart'); if(!ctx) return;
  if(miniChart) {{
    miniChart.data.labels=labels;
    miniChart.data.datasets[0].data=values;
    miniChart.update('none');
    return;
  }}
  miniChart=new Chart(ctx,{{
    type:'line',
    data:{{labels,datasets:[{{
      data:values,borderColor:'#34d399',borderWidth:2,
      backgroundColor:'rgba(52,211,153,.08)',fill:true,tension:.35,
      pointRadius:0,pointHoverRadius:5,pointHoverBackgroundColor:'#34d399'
    }}]}},
    options:{{
      responsive:true,maintainAspectRatio:false,
      interaction:{{mode:'index',intersect:false}},
      layout:{{padding:{{top:4,right:6,bottom:2,left:2}}}},
      plugins:{{legend:{{display:false}},tooltip:{{
        backgroundColor:'#111a2b',borderColor:'#22314d',borderWidth:1,
        titleFont:{{size:12}},bodyFont:{{size:13}},
        padding:10,
        callbacks:{{label:ctx=>'$'+parseFloat(ctx.raw).toFixed(2)}}
      }}}},
      scales:{{
        x:{{display:false}},
        y:{{grid:{{color:'rgba(34,49,77,.55)'}},
            ticks:{{color:'#7c8da6',font:{{size:10}},maxTicks:5,
              callback:v=>{{
                const n=Number(v);
                if (Math.abs(n)>=1000) return '$'+(n/1000).toFixed(1)+'k';
                return '$'+n.toFixed(0);
              }}
            }},
            border:{{color:'#22314d'}}}}
      }}
    }}
  }});
}}

// = Report charts (lazy) =
function initReportCharts() {{
  if (!rptEquity) {{
    const ctx=document.getElementById('rptEquityChart'); if(!ctx) return;
    rptEquity=new Chart(ctx,{{
      type:'line',
      data:{{labels:eqLabels,datasets:[
        {{label:'Equity',data:eqValues,borderColor:'#38bdf8',borderWidth:2,backgroundColor:'rgba(56,189,248,.08)',fill:true,tension:.3,pointRadius:0}},
        {{label:'Drawdown %',data:ddValues,borderColor:'#fb7185',borderWidth:1.5,backgroundColor:'rgba(251,113,133,.07)',fill:true,tension:.3,pointRadius:0,yAxisID:'y2'}}
      ]}},
      options:{{
        responsive:true,maintainAspectRatio:false,
        interaction:{{mode:'index',intersect:false}},
        plugins:{{legend:{{labels:{{color:'#a7b4c8',boxWidth:12}},position:'top'}},
                 tooltip:{{backgroundColor:'#111a2b',borderColor:'#22314d',borderWidth:1}}}},
        scales:{{
          x:{{ticks:{{color:'#7c8da6',maxTicksLimit:8,font:{{size:10}}}},grid:{{color:'rgba(34,49,77,.45)'}},border:{{color:'#22314d'}}}},
          y:{{ticks:{{color:'#7c8da6',font:{{size:10}},callback:v=>'$'+v.toFixed(0)}},grid:{{color:'rgba(34,49,77,.45)'}},border:{{color:'#22314d'}}}},
          y2:{{position:'right',ticks:{{color:'#7c8da6',font:{{size:10}},callback:v=>v.toFixed(1)+'%'}},grid:{{display:false}},border:{{color:'#22314d'}}}}
        }}
      }}
    }});
  }}
  if (!rptMonthly && mthLabels.length>0) {{
    const ctx2=document.getElementById('rptMonthlyChart'); if(!ctx2) return;
    const colors=mthGains.map(v=>v>=0?'rgba(52,211,153,.75)':'rgba(251,113,133,.75)');
    rptMonthly=new Chart(ctx2,{{
      type:'bar',
      data:{{labels:mthLabels,datasets:[{{
        label:'Monthly Return %',data:mthGains,backgroundColor:colors,borderRadius:4
      }}]}},
      options:{{
        responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},tooltip:{{backgroundColor:'#111a2b',borderColor:'#22314d',borderWidth:1,callbacks:{{label:ctx=>ctx.raw.toFixed(2)+'%'}}}}}},
        scales:{{
          x:{{ticks:{{color:'#7c8da6',font:{{size:10}}}},grid:{{color:'rgba(34,49,77,.35)'}},border:{{color:'#22314d'}}}},
          y:{{ticks:{{color:'#7c8da6',font:{{size:10}},callback:v=>v+'%'}},grid:{{color:'rgba(34,49,77,.45)'}},border:{{color:'#22314d'}}}}
        }}
      }}
    }});
  }}
}}

// = API / WebSocket =
async function refreshData() {{
  try {{
    const r=await fetch('/api/dashboard'); if(!r.ok) return;
    handleData(await r.json());
  }} catch(e){{}}
}}

function handleData(data) {{
  updateMetrics(data);
  updatePositions(data.positions||[]);
  updateTrades(data.trades||[]);
  document.getElementById('lastUpdate').textContent='Updated '+new Date().toLocaleTimeString();
  if (data.report&&data.report.equity_curve&&data.report.equity_curve.length>1) {{
    const pts=data.report.equity_curve.slice(-120);
    initMiniChart(pts.map(p=>(p.date||'').toString().slice(0,10)), pts.map(p=>parseFloat(p.equity||0)));
    if (rptEquity) {{
      rptEquity.data.labels=pts.map(p=>(p.date||'').toString().slice(0,10));
      rptEquity.data.datasets[0].data=pts.map(p=>parseFloat(p.equity||0));
      rptEquity.data.datasets[1].data=pts.map(p=>parseFloat(p.drawdown||0));
      rptEquity.update('none');
    }}
  }}
  if (data.report&&data.report.periods) {{
    const per=data.report.periods;
    [['today'],['week'],['month'],['year'],['all']].forEach(([k])=>{{
      const row=document.getElementById('period-'+k);
      if (!row||!per[k]) return;
      const d=per[k];
      const pnl=parseFloat(d.profit||d.pnl||d.net_profit||0);
      const trades=parseInt(d.trades||d.total_trades||0);
      const wr=parseFloat(d.win_rate||0);
      const pf=parseFloat(d.profit_factor||0);
      const sign=pnl>=0?'+':'';
      const clr=pnl>=0?'pos':'neg';
      const cells=row.querySelectorAll('td');
      if(cells.length>=5){{
        cells[1].textContent=trades;
        cells[2].innerHTML='<span class="'+clr+'">'+sign+'$'+pnl.toFixed(2)+'</span>';
        cells[3].textContent=wr.toFixed(1)+'%';
        cells[4].textContent=pf.toFixed(2);
      }}
    }});
  }}
}}

async function closePos(tid,sym,side) {{
  if(!confirm('Close position?\\n\\nSymbol: '+sym+'\\nSide: '+side+'\\n\\nCloses via broker API, or deletes if phantom.')) return;
  try {{
    const r=await fetch('/api/close_position/'+tid,{{method:'POST',headers:{{'Content-Type':'application/json'}}}});
    const res=await r.json();
    if(res.success) {{ alert(res.message||'Position closed'); setTimeout(refreshData,1200); }}
    else alert('Error: '+(res.error||'Failed'));
  }} catch(e){{alert('Error: '+e.message)}}
}}

async function purgeZeroTrades() {{
  try {{
    const r=await fetch('/api/purge_zero_trades',{{method:'POST',headers:{{'Content-Type':'application/json'}}}});
    const res=await r.json();
    if(res.success && res.deleted>0) {{
      document.getElementById('importedBanner').style.display='none';
      setTimeout(refreshData,600);
    }}
  }} catch(e){{}}
}}

async function purgePhantomOpens() {{
  try {{
    const r=await fetch('/api/purge_phantom_opens',{{method:'POST',headers:{{'Content-Type':'application/json'}}}});
    const res=await r.json();
    if(res.success && res.deleted>0) setTimeout(refreshData,600);
  }} catch(e){{}}
}}

let ws=null, wsRetries=0;
function connectWS() {{
  const proto=location.protocol==='https:'?'wss:':'ws:';
  ws=new WebSocket(proto+'//'+location.host+'/ws');
  ws.onopen=()=>{{
    wsRetries=0; document.getElementById('lastUpdate').textContent='Connected';
    setTimeout(purgeZeroTrades,2000);
    setTimeout(purgePhantomOpens,2500);
  }};
  ws.onmessage=e=>{{ try{{handleData(JSON.parse(e.data))}}catch(ex){{}} }};
  ws.onclose=()=>{{
    wsRetries++; document.getElementById('lastUpdate').textContent='Reconnecting...';
    setTimeout(connectWS, Math.min(wsRetries*2000,30000));
  }};
}}

// = Cost drift panel =
async function loadCostDrift() {{
  const el=document.getElementById('costDriftBody'); if(!el) return;
  try {{
    const r=await fetch('/api/cost_drift?weeks=8'); if(!r.ok) throw new Error('unavailable');
    const d=await r.json();
    const rows=(d.rows||[]).slice(-4).reverse();
    if(!rows.length) {{
      el.innerHTML='<p class="panel-note" style="margin-top:0">No fill-cost data yet. Slippage and spread versus the cost model will appear here once orders fill.</p>';
      return;
    }}
    el.innerHTML=rows.map(row=>{{
      const slip=row.slippage_bps&&row.slippage_bps.mean!=null?row.slippage_bps.mean.toFixed(1)+' bps':'-';
      const drift=row.slippage_drift_bps!=null?((row.slippage_drift_bps>=0?'+':'')+row.slippage_drift_bps.toFixed(1)+' vs model'):'';
      const alert=row.drift_alert?' <span class="status-chip">Drift alert</span>':'';
      return `<div class="drift-row"><div>${{row.week}} &middot; ${{row.asset_class}}${{alert}}<div class="dr-meta">${{row.fills}} fills</div></div>`+
             `<div style="text-align:right">${{slip}}<div class="dr-meta">${{drift}}</div></div></div>`;
    }}).join('');
  }} catch(e) {{
    el.innerHTML='<p class="panel-note" style="margin-top:0">Execution cost data unavailable right now.</p>';
  }}
}}

// = Bootstrap =
initMiniChart(eqLabels, eqValues);
connectWS();
refreshData();
loadCostDrift();
setInterval(refreshData, 15000);
setInterval(loadCostDrift, 120000);
</script>
</body>
</html>"""
    return html


def _generate_reports_html(report_data: Dict) -> str:
    """Generate comprehensive HTML reports page similar to MyFxBook"""
    
    general = report_data.get('general', {})
    periods = report_data.get('periods', {})
    advanced = report_data.get('advanced', {})
    equity_curve = report_data.get('equity_curve', [])
    monthly = report_data.get('monthly_analytics', [])
    strategy_leaderboard = report_data.get('strategy_leaderboard', [])
    
    # Prepare equity curve data for Chart.js
    equity_labels = [str(point.get('date', ''))[:10] for point in equity_curve[-100:] if isinstance(point, dict)] if equity_curve else []
    equity_values = [float(point.get('equity', 0.0) or 0.0) for point in equity_curve[-100:] if isinstance(point, dict)] if equity_curve else []
    drawdown_values = [float(point.get('drawdown', 0.0) or 0.0) for point in equity_curve[-100:] if isinstance(point, dict)] if equity_curve else []
    
    # Prepare monthly data
    monthly_labels = [str(m.get('month', '')) for m in monthly if isinstance(m, dict)]
    monthly_gains = [float(m.get('gain_pct', 0.0) or 0.0) for m in monthly if isinstance(m, dict)]
    monthly_data_json = json.dumps([m for m in monthly if isinstance(m, dict)])

    # Build Strategy Leaderboard table rows (ranked by net profit, most profitable first)
    def _pf_badge(pf):
        if pf >= 1.5:
            return '#10b981'  # green
        if pf >= 1.0:
            return '#f59e0b'  # amber
        return '#ef4444'      # red

    leaderboard_rows = ""
    if strategy_leaderboard:
        for row in strategy_leaderboard:
            pf_display = "∞" if row.get('profit_factor', 0) >= 999 else f"{row.get('profit_factor', 0):.2f}"
            pf_color = _pf_badge(row.get('profit_factor', 0))
            net_color = '#10b981' if row.get('net_profit', 0) >= 0 else '#ef4444'
            leaderboard_rows += f'''
                <tr>
                    <td style="font-weight:600;">{row.get('strategy', 'unknown')}</td>
                    <td>{row.get('total_trades', 0)}</td>
                    <td>{row.get('win_rate', 0):.1f}%</td>
                    <td style="color:{pf_color}; font-weight:600;">{pf_display}</td>
                    <td style="color:{net_color}; font-weight:600;">${row.get('net_profit', 0):,.2f}</td>
                    <td>${row.get('expectancy', 0):,.2f}</td>
                    <td>${row.get('average_win', 0):,.2f}</td>
                    <td>${row.get('average_loss', 0):,.2f}</td>
                </tr>'''
    else:
        leaderboard_rows = '<tr><td colspan="8" style="text-align:center; color:#999; padding:20px;">No resolved trades yet — leaderboard will populate as strategies close positions.</td></tr>'
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>SmartTrader - Performance Reports</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@3.9.1/dist/chart.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-datalabels@2.0.0"></script>
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; }}
            body {{ 
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
                background: #f5f7fa;
                color: #333;
                padding: 20px;
            }}
            .container {{ max-width: 1400px; margin: 0 auto; }}
            .header {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                border-radius: 10px;
                margin-bottom: 20px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }}
            .header h1 {{ font-size: 32px; margin-bottom: 10px; }}
            .header p {{ opacity: 0.9; }}
            .nav {{ 
                background: white;
                padding: 15px 30px;
                border-radius: 10px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .nav a {{
                color: #667eea;
                text-decoration: none;
                margin-right: 20px;
                font-weight: 500;
                padding: 8px 16px;
                border-radius: 5px;
                transition: background 0.2s;
            }}
            .nav a:hover {{ background: #f0f0f0; }}
            .nav a.active {{ background: #667eea; color: white; }}
            .card {{
                background: white;
                border-radius: 10px;
                padding: 25px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .card h2 {{
                font-size: 20px;
                margin-bottom: 20px;
                color: #333;
                border-bottom: 2px solid #667eea;
                padding-bottom: 10px;
            }}
            .metrics-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-bottom: 20px;
            }}
            .metric {{
                text-align: center;
                padding: 15px;
                background: #f8f9fa;
                border-radius: 8px;
            }}
            .metric-value {{
                font-size: 24px;
                font-weight: bold;
                margin-bottom: 5px;
            }}
            .metric-label {{
                font-size: 12px;
                color: #666;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }}
            .positive {{ color: #28a745; }}
            .negative {{ color: #dc3545; }}
            .neutral {{ color: #666; }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 15px;
            }}
            th, td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #e0e0e0;
            }}
            th {{
                background: #f8f9fa;
                font-weight: 600;
                color: #333;
            }}
            tr:hover {{ background: #f8f9fa; }}
            .chart-container {{
                position: relative;
                height: 400px;
                margin-top: 20px;
            }}
            .tabs {{
                display: flex;
                border-bottom: 2px solid #e0e0e0;
                margin-bottom: 20px;
            }}
            .tab {{
                padding: 12px 24px;
                cursor: pointer;
                border: none;
                background: none;
                font-size: 14px;
                font-weight: 500;
                color: #666;
                transition: all 0.2s;
            }}
            .tab:hover {{ color: #667eea; }}
            .tab.active {{
                color: #667eea;
                border-bottom: 2px solid #667eea;
            }}
            .tab-content {{
                display: none;
            }}
            .tab-content.active {{
                display: block;
            }}
            .progress-bar {{
                height: 20px;
                background: #e0e0e0;
                border-radius: 10px;
                overflow: hidden;
                margin: 10px 0;
            }}
            .progress-fill {{
                height: 100%;
                background: linear-gradient(90deg, #28a745, #20c997);
                transition: width 0.3s;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1> SmartTrader Performance Reports</h1>
                <p>Comprehensive trading analytics and statistics</p>
            </div>
            
            <div class="nav">
                <a href="/">Dashboard</a>
                <a href="/reports" class="active">Reports</a>
            </div>
            
            <!-- General Account Info -->
            <div class="card">
                <h2> General Account Information</h2>
                <div class="metrics-grid">
                    <div class="metric">
                        <div class="metric-value {('positive' if general.get('net_profit', 0) >= 0 else 'negative')}">
                            ${general.get('net_profit', 0):,.2f}
                        </div>
                        <div class="metric-label">Net Profit</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value positive">
                            {general.get('win_rate', 0):.1f}%
                        </div>
                        <div class="metric-label">Win Rate</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value negative">
                            {general.get('loss_rate', 0):.1f}%
                        </div>
                        <div class="metric-label">Loss Rate</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value neutral">
                            {general.get('total_trades', 0)}
                        </div>
                        <div class="metric-label">Total Trades</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value {('positive' if general.get('profit_factor', 0) >= 1 else 'negative')}">
                            {general.get('profit_factor', 0):.2f}
                        </div>
                        <div class="metric-label">Profit Factor</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value negative">
                            {advanced.get('max_drawdown', 0):.2f}%
                        </div>
                        <div class="metric-label">Max Drawdown</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value neutral">
                            {advanced.get('sharpe_ratio', 0):.2f}
                        </div>
                        <div class="metric-label">Sharpe Ratio</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value {('positive' if general.get('average_win', 0) >= abs(general.get('average_loss', 0)) else 'negative')}">
                            ${general.get('average_win', 0):,.2f}
                        </div>
                        <div class="metric-label">Avg Win</div>
                    </div>
                </div>
                
                <div style="margin-top: 30px;">
                    <h3 style="margin-bottom: 15px;">Longs vs Shorts</h3>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                        <div>
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                                <span>Longs Won:</span>
                                <strong>{general.get('longs_won', 0)}/{general.get('longs_total', 0)} ({general.get('longs_total', 0) and (general.get('longs_won', 0)/general.get('longs_total', 0)*100) or 0:.1f}%)</strong>
                            </div>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: {general.get('longs_total', 0) and (general.get('longs_won', 0)/general.get('longs_total', 0)*100) or 0}%"></div>
                            </div>
                        </div>
                        <div>
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                                <span>Shorts Won:</span>
                                <strong>{general.get('shorts_won', 0)}/{general.get('shorts_total', 0)} ({general.get('shorts_total', 0) and (general.get('shorts_won', 0)/general.get('shorts_total', 0)*100) or 0:.1f}%)</strong>
                            </div>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: {general.get('shorts_total', 0) and (general.get('shorts_won', 0)/general.get('shorts_total', 0)*100) or 0}%"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Performance Chart -->
            <div class="card">
                <h2> Equity Curve</h2>
                <div class="tabs">
                    <button class="tab active" onclick="switchTab('equity')">Equity</button>
                    <button class="tab" onclick="switchTab('drawdown')">Drawdown</button>
                </div>
                <div id="equity" class="tab-content active">
                    <div class="chart-container">
                        <canvas id="equityChart"></canvas>
                    </div>
                </div>
                <div id="drawdown" class="tab-content">
                    <div class="chart-container">
                        <canvas id="drawdownChart"></canvas>
                    </div>
                </div>
            </div>
            
            <!-- Period Statistics -->
            <div class="card">
                <h2> Trading Periods</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Period</th>
                            <th>Gain</th>
                            <th>Profit</th>
                            <th>Win Rate</th>
                            <th>Trades</th>
                            <th>Winning</th>
                            <th>Losing</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td><strong>Today</strong></td>
                            <td class="{('positive' if periods.get('today', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('today', {}).get('profit', 0):,.2f}
                            </td>
                            <td class="{('positive' if periods.get('today', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('today', {}).get('profit', 0):,.2f}
                            </td>
                            <td>{periods.get('today', {}).get('win_rate', 0):.1f}%</td>
                            <td>{periods.get('today', {}).get('trades', 0)}</td>
                            <td class="positive">{periods.get('today', {}).get('winning_trades', 0)}</td>
                            <td class="negative">{periods.get('today', {}).get('losing_trades', 0)}</td>
                        </tr>
                        <tr>
                            <td><strong>This Week</strong></td>
                            <td class="{('positive' if periods.get('week', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('week', {}).get('profit', 0):,.2f}
                            </td>
                            <td class="{('positive' if periods.get('week', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('week', {}).get('profit', 0):,.2f}
                            </td>
                            <td>{periods.get('week', {}).get('win_rate', 0):.1f}%</td>
                            <td>{periods.get('week', {}).get('trades', 0)}</td>
                            <td class="positive">{periods.get('week', {}).get('winning_trades', 0)}</td>
                            <td class="negative">{periods.get('week', {}).get('losing_trades', 0)}</td>
                        </tr>
                        <tr>
                            <td><strong>This Month</strong></td>
                            <td class="{('positive' if periods.get('month', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('month', {}).get('profit', 0):,.2f}
                            </td>
                            <td class="{('positive' if periods.get('month', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('month', {}).get('profit', 0):,.2f}
                            </td>
                            <td>{periods.get('month', {}).get('win_rate', 0):.1f}%</td>
                            <td>{periods.get('month', {}).get('trades', 0)}</td>
                            <td class="positive">{periods.get('month', {}).get('winning_trades', 0)}</td>
                            <td class="negative">{periods.get('month', {}).get('losing_trades', 0)}</td>
                        </tr>
                        <tr>
                            <td><strong>This Year</strong></td>
                            <td class="{('positive' if periods.get('year', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('year', {}).get('profit', 0):,.2f}
                            </td>
                            <td class="{('positive' if periods.get('year', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('year', {}).get('profit', 0):,.2f}
                            </td>
                            <td>{periods.get('year', {}).get('win_rate', 0):.1f}%</td>
                            <td>{periods.get('year', {}).get('trades', 0)}</td>
                            <td class="positive">{periods.get('year', {}).get('winning_trades', 0)}</td>
                            <td class="negative">{periods.get('year', {}).get('losing_trades', 0)}</td>
                        </tr>
                        <tr>
                            <td><strong>All Time</strong></td>
                            <td class="{('positive' if periods.get('all', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('all', {}).get('profit', 0):,.2f}
                            </td>
                            <td class="{('positive' if periods.get('all', {}).get('profit', 0) >= 0 else 'negative')}">
                                ${periods.get('all', {}).get('profit', 0):,.2f}
                            </td>
                            <td>{periods.get('all', {}).get('win_rate', 0):.1f}%</td>
                            <td>{periods.get('all', {}).get('trades', 0)}</td>
                            <td class="positive">{periods.get('all', {}).get('winning_trades', 0)}</td>
                            <td class="negative">{periods.get('all', {}).get('losing_trades', 0)}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            
            <!-- Advanced Statistics -->
            <div class="card">
                <h2> Advanced Statistics</h2>
                <div class="metrics-grid">
                    <div class="metric">
                        <div class="metric-value neutral">
                            {advanced.get('sharpe_ratio', 0):.2f}
                        </div>
                        <div class="metric-label">Sharpe Ratio</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value neutral">
                            {advanced.get('sortino_ratio', 0):.2f}
                        </div>
                        <div class="metric-label">Sortino Ratio</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value negative">
                            {advanced.get('max_drawdown', 0):.2f}%
                        </div>
                        <div class="metric-label">Max Drawdown</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value neutral">
                            ${advanced.get('standard_deviation', 0):,.2f}
                        </div>
                        <div class="metric-label">Std Deviation</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value {('positive' if advanced.get('expectancy', 0) >= 0 else 'negative')}">
                            ${advanced.get('expectancy', 0):,.2f}
                        </div>
                        <div class="metric-label">Expectancy</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value {('positive' if advanced.get('average_trade', 0) >= 0 else 'negative')}">
                            ${advanced.get('average_trade', 0):,.2f}
                        </div>
                        <div class="metric-label">Avg Trade</div>
                    </div>
                </div>
            </div>
            
            <!-- Monthly Analytics -->
            <div class="card">
                <div style="display: flex; justify-content: flex-start; align-items: center; border-bottom: 2px solid #e0e0e0; margin-bottom: 20px;">
                    <h2 style="margin-bottom: 0; border-bottom: none; padding-right: 20px;"> Monthly Analytics</h2>
                    <div class="tabs" style="border-bottom: none; margin-bottom: 0;" id="monthly-tabs-reports">
                    </div>
                </div>
                <div class="chart-container">
                    <canvas id="monthlyChartReports"></canvas>
                </div>
            </div>

            <!-- Strategy Leaderboard -->
            <div class="card">
                <h2>🏆 Strategy Leaderboard</h2>
                <p style="color:#888; margin-bottom:16px; font-size:14px;">
                    Per-strategy performance across all resolved paper trades — use this to see which
                    strategies are actually working so you can reweight or disable underperformers.
                </p>
                <div style="overflow-x:auto;">
                    <table style="width:100%; border-collapse:collapse; font-size:14px;">
                        <thead>
                            <tr style="text-align:left; border-bottom:2px solid #e0e0e0;">
                                <th style="padding:10px;">Strategy</th>
                                <th style="padding:10px;">Trades</th>
                                <th style="padding:10px;">Win Rate</th>
                                <th style="padding:10px;">Profit Factor</th>
                                <th style="padding:10px;">Net P&L</th>
                                <th style="padding:10px;">Expectancy</th>
                                <th style="padding:10px;">Avg Win</th>
                                <th style="padding:10px;">Avg Loss</th>
                            </tr>
                        </thead>
                        <tbody>
                            {leaderboard_rows}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        
        <script>
            function switchTab(tabName) {{
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                event.target.classList.add('active');
                document.getElementById(tabName).classList.add('active');
            }}
            
            // Equity Chart
            const equityCtx = document.getElementById('equityChart').getContext('2d');
            new Chart(equityCtx, {{
                type: 'line',
                data: {{
                    labels: {json.dumps(equity_labels)},
                    datasets: [{{
                        label: 'Equity',
                        data: {json.dumps(equity_values)},
                        borderColor: '#667eea',
                        backgroundColor: 'rgba(102, 126, 234, 0.1)',
                        tension: 0.4,
                        fill: true
                    }}]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        legend: {{ display: true }},
                        title: {{ display: true, text: 'Equity Curve' }}
                    }},
                    scales: {{
                        y: {{ beginAtZero: false }}
                    }}
                }}
            }});
            
            // Drawdown Chart
            const drawdownCtx = document.getElementById('drawdownChart').getContext('2d');
            new Chart(drawdownCtx, {{
                type: 'line',
                data: {{
                    labels: {json.dumps(equity_labels)},
                    datasets: [{{
                        label: 'Drawdown %',
                        data: {json.dumps(drawdown_values)},
                        borderColor: '#dc3545',
                        backgroundColor: 'rgba(220, 53, 69, 0.1)',
                        tension: 0.4,
                        fill: true
                    }}]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        legend: {{ display: true }},
                        title: {{ display: true, text: 'Drawdown %' }}
                    }},
                    scales: {{
                        y: {{ beginAtZero: true }}
                    }}
                }}
            }});
            
            // Monthly Data Global
            window.monthlyDataReports = {monthly_data_json};
            window.monthlyChartInstanceReports = null;

            function renderMonthlyChartReports(year) {{
                const yearData = window.monthlyDataReports.filter(d => d.year === String(year));
                const labels = yearData.map(d => d.month);
                const gains = yearData.map(d => parseFloat(d.gain_pct).toFixed(2));
                const colors = ['#b388b8', '#e38484', '#61b3b1', '#fdb68b', '#b9d66f', '#77a4e6', '#c9c27f', '#d78ec5', '#8cd2b8', '#e3b26c', '#67a3a1', '#e88f8f'];
                
                const ctx = document.getElementById('monthlyChartReports').getContext('2d');
                if (window.monthlyChartInstanceReports) {{
                    window.monthlyChartInstanceReports.destroy();
                }}
                
                window.monthlyChartInstanceReports = new Chart(ctx, {{
                    type: 'bar',
                    data: {{
                        labels: labels,
                        datasets: [{{
                            label: 'Monthly Gain(Change)',
                            data: gains,
                            backgroundColor: labels.map((l, i) => colors[i % colors.length])
                        }}]
                    }},
                    plugins: [ChartDataLabels],
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {{
                            legend: {{ display: false }},
                            title: {{ display: true, text: 'Monthly Gain(Change)', font: {{ size: 16 }} }},
                            datalabels: {{
                                anchor: 'end',
                                align: 'top',
                                formatter: function(value) {{ return value + "%"; }},
                                font: {{ weight: 'bold' }}
                            }}
                        }},
                        scales: {{
                            y: {{
                                beginAtZero: true,
                                ticks: {{ callback: function(value) {{ return value + "%" }} }},
                                suggestedMax: Math.max(...gains.map(Number)) * 1.2
                            }}
                        }}
                    }}
                }});
                
                document.querySelectorAll('#monthly-tabs-reports .tab').forEach(t => {{
                    if (t.textContent === String(year)) {{ t.classList.add('active'); }}
                    else {{ t.classList.remove('active'); }}
                }});
            }}

            // Setup tabs and render initial chart
            if (window.monthlyDataReports && window.monthlyDataReports.length > 0) {{
                const monthlyTabsDiv = document.getElementById('monthly-tabs-reports');
                const years = [...new Set(window.monthlyDataReports.map(d => d.year))].sort();
                if (years.length > 0 && monthlyTabsDiv) {{
                    years.forEach(year => {{
                        const btn = document.createElement('button');
                        btn.className = 'tab';
                        btn.textContent = year;
                        btn.onclick = () => renderMonthlyChartReports(year);
                        monthlyTabsDiv.appendChild(btn);
                    }});
                    renderMonthlyChartReports(years[years.length - 1]);
                }}
            }}
        </script>
    </body>
    </html>
    """
    return html

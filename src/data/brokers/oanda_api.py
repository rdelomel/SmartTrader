"""OANDA API implementation for forex trading"""

import requests
import time
from typing import Dict, List, Optional
from datetime import datetime
import logging
from .base_broker import BaseBroker, OrderSide, OrderType, OrderStatus
from .http_resilience import resilient_session

logger = logging.getLogger(__name__)


class OANDABroker(BaseBroker):
    """OANDA broker implementation for forex trading."""

    def __init__(self, api_key: str, api_secret: str = None, account_id: str = None, testnet: bool = True):
        super().__init__()
        self.api_key = api_key
        self.account_id = account_id
        self.testnet = bool(testnet)
        self.environment = 'practice' if self.testnet else 'live'
        self.is_paper = self.testnet  # DEMO / practice account — never treat as funded live
        environment = self.environment
        self.base_url = 'https://api-fxpractice.oanda.com' if environment == 'practice' else 'https://api-fxtrade.oanda.com'
        # Retry reads (GET) only, incl. Cloudflare 520/522/524 which the
        # practice API returned all day 2026-12-20; orders are POST/PUT and
        # must never be replayed automatically. Default timeout on every call.
        self.session = resilient_session({
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'Accept-Datetime-Format': 'RFC3339'
        })

    @staticmethod
    def _to_oanda_fmt(symbol: str) -> str:
        """Normalise symbol to OANDA underscore format (EUR/USD -> EUR_USD)."""
        return symbol.replace('/', '_').upper()

    CONNECT_ATTEMPTS = 4
    CONNECT_BACKOFF_SECONDS = (2, 5, 10)

    def connect(self) -> bool:
        """Connect to OANDA and verify credentials.

        Retries with backoff: the practice API intermittently answers valid tokens
        with 401/5xx/timeouts, and a single failure used to disable the broker.
        """
        import time
        last_error = None
        for attempt in range(1, self.CONNECT_ATTEMPTS + 1):
            try:
                # Content-Type is irrelevant on a GET; drop it for this call.
                response = self.session.get(f"{self.base_url}/v3/accounts",
                                            headers={'Content-Type': None}, timeout=20)
                response.raise_for_status()
                accounts = response.json().get('accounts', [])
                if not accounts:
                    logger.error("No OANDA accounts found")
                    self.connected = False
                    return False
                if not self.account_id:
                    self.account_id = accounts[0]['id']
                    logger.info(f"Auto-detected OANDA account ID: {self.account_id}")
                self.connected = True
                self.note_read_success()
                logger.info("Connected to OANDA")
                return True
            except Exception as e:
                last_error = e
                if attempt < self.CONNECT_ATTEMPTS:
                    delay = self.CONNECT_BACKOFF_SECONDS[min(attempt - 1, len(self.CONNECT_BACKOFF_SECONDS) - 1)]
                    logger.warning(f"OANDA connect attempt {attempt}/{self.CONNECT_ATTEMPTS} failed: {e}; retrying in {delay}s")
                    time.sleep(delay)
        logger.error(f"Failed to connect to OANDA: {last_error}")
        self.connected = False
        return False

    def disconnect(self) -> bool:
        self.connected = False
        return True

    def get_historical_data(
        self,
        symbol: str,
        timeframe: str = '1H',
        periods: int = 100,
        start_date=None,
        end_date=None
    ):
        """Fetch OHLCV data from OANDA."""
        import pandas as pd
        if not self.ensure_connected() or not self.read_allowed():
            return pd.DataFrame()
        try:
            gran_map = {
                '1m': 'M1', '5m': 'M5', '15m': 'M15', '30m': 'M30',
                '1h': 'H1', '1H': 'H1', '4h': 'H4', '4H': 'H4',
                '1d': 'D', '1D': 'D', 'D': 'D'
            }
            granularity = gran_map.get(timeframe, 'H1')
            params = {'granularity': granularity, 'count': periods, 'price': 'M'}

            def _fmt(dt):
                """Format datetime as RFC3339Z — no dual-suffix like +00:00Z."""
                from datetime import timezone as _tz
                if dt.tzinfo is not None:
                    dt = dt.astimezone(_tz.utc).replace(tzinfo=None)
                return dt.strftime('%Y-%m-%dT%H:%M:%S') + 'Z'

            if start_date:
                params['from'] = _fmt(start_date)
                params.pop('count', None)
            if end_date:
                params['to'] = _fmt(end_date)
            # OANDA instrument IDs use underscores (EUR_USD not EUR/USD)
            oanda_symbol = symbol.replace('/', '_')
            url = f"{self.base_url}/v3/instruments/{oanda_symbol}/candles"
            response = self.session.get(url, params=params)
            if response.status_code == 400 and ('from' in params or 'to' in params):
                # Fallback: date-range request rejected — retry with count-only
                logger.warning(f"OANDA date-range request failed for {oanda_symbol}, falling back to count={periods}")
                fallback_params = {'granularity': granularity, 'count': periods, 'price': 'M'}
                response = self.session.get(url, params=fallback_params)
            response.raise_for_status()
            data = response.json()
            candles = data.get('candles', [])
            if not candles:
                return pd.DataFrame()
            rows = []
            for c in candles:
                if c.get('complete', True):
                    mid = c.get('mid', {})
                    rows.append({
                        'timestamp': pd.to_datetime(c['time']),
                        'open': float(mid.get('o', 0)),
                        'high': float(mid.get('h', 0)),
                        'low': float(mid.get('l', 0)),
                        'close': float(mid.get('c', 0)),
                        'volume': int(c.get('volume', 0))
                    })
            df = pd.DataFrame(rows)
            if not df.empty:
                df.set_index('timestamp', inplace=True)
            self.note_read_success()
            return df
        except Exception as e:
            self.note_read_failure(f'OANDA historical data {symbol}', e)
            import pandas as pd
            return pd.DataFrame()

    def get_current_price(self, symbol: str) -> float:
        """Get current bid/ask midpoint for a symbol."""
        if not self.ensure_connected() or not self.read_allowed():
            return 0.0
        try:
            symbol = self._to_oanda_fmt(symbol)
            url = f"{self.base_url}/v3/accounts/{self.account_id}/pricing"
            response = self.session.get(url, params={'instruments': symbol})
            response.raise_for_status()
            data = response.json()
            prices = data.get('prices', [])
            if not prices:
                return 0.0
            price = prices[0]
            bid = float(price.get('bids', [{}])[0].get('price', 0))
            ask = float(price.get('asks', [{}])[0].get('price', 0))
            self.note_read_success()
            return (bid + ask) / 2.0
        except Exception as e:
            self.note_read_failure(f'OANDA current price {symbol}', e)
            return 0.0

    def get_quote(self, symbol: str) -> Dict:
        """Live bid/ask for pre-trade spread checks."""
        if not self.ensure_connected() or not self.read_allowed():
            return {}
        try:
            symbol = self._to_oanda_fmt(symbol)
            response = self.session.get(
                f"{self.base_url}/v3/accounts/{self.account_id}/pricing",
                params={'instruments': symbol})
            response.raise_for_status()
            prices = response.json().get('prices', [])
            if not prices:
                return {}
            price = prices[0]
            self.note_read_success()
            return {'bid': float(price.get('bids', [{}])[0].get('price', 0)),
                    'ask': float(price.get('asks', [{}])[0].get('price', 0))}
        except Exception as e:
            self.note_read_failure(f'OANDA quote {symbol}', e)
            return {}

    def _get_account_details(self) -> Optional[Dict]:
        """Fetch full account details from OANDA.

        None means unavailable (circuit open or fetch failed); callers serve
        last-good balance/positions rather than zeros/[].
        """
        if not self.read_allowed():
            return None
        try:
            response = self.session.get(f"{self.base_url}/v3/accounts/{self.account_id}")
            response.raise_for_status()
            account = response.json().get('account', {})
            self.note_read_success()
            return account
        except Exception as e:
            self.note_read_failure('OANDA account details', e)
            return None

    def get_account_balance(self) -> Dict[str, float]:
        """Get account balance and margin info."""
        if not self.ensure_connected():
            return {'balance': 0.0, 'equity': 0.0, 'margin_used': 0.0, 'margin_available': 0.0}
        zero = {'balance': 0.0, 'equity': 0.0, 'margin_used': 0.0, 'margin_available': 0.0}
        try:
            account = self._get_account_details()
            if not account:
                return self.cached_balance(zero)
            return self.cache_balance({
                'balance': float(account.get('balance', 0)),
                'equity': float(account.get('NAV', 0)),
                'margin_used': float(account.get('marginUsed', 0)),
                'margin_available': float(account.get('marginAvailable', 0)),
                'unrealized_pnl': float(account.get('unrealizedPL', 0)),
                'currency': account.get('currency', 'USD'),
                'account_id': self.account_id,
            })
        except Exception as e:
            self.note_read_failure('OANDA account balance', e)
            return self.cached_balance(zero)

    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        **kwargs
    ) -> Dict:
        """Place an order on OANDA."""
        if not self.ensure_connected():
            return {'success': False, 'error': 'Not connected'}
        try:
            symbol = self._to_oanda_fmt(symbol)
            units = quantity if side == OrderSide.BUY else -quantity

            def get_price_precision(instrument: str) -> int:
                major_pairs = ['EUR_USD', 'GBP_USD', 'USD_JPY', 'USD_CHF',
                               'USD_CAD', 'AUD_USD', 'NZD_USD']
                jpy_pairs = ['USD_JPY', 'EUR_JPY', 'GBP_JPY', 'AUD_JPY',
                             'NZD_JPY', 'CAD_JPY', 'CHF_JPY']
                if any(jpy in instrument for jpy in jpy_pairs):
                    return 3
                return 5

            order_body: Dict = {}
            if order_type == OrderType.MARKET:
                order_body = {
                    'order': {
                        'type': 'MARKET',
                        'instrument': symbol,
                        'units': str(int(units)) if abs(units) >= 1 else str(units),
                        'timeInForce': 'FOK',
                        'positionFill': 'DEFAULT'
                    }
                }
            elif order_type == OrderType.LIMIT and price is not None:
                precision = get_price_precision(symbol)
                order_body = {
                    'order': {
                        'type': 'LIMIT',
                        'instrument': symbol,
                        'units': str(int(units)) if abs(units) >= 1 else str(units),
                        'price': str(round(price, precision)),
                        # Marketable-limit entries carry an expiry so an
                        # unfilled order cannot live on if the engine dies.
                        'timeInForce': 'GTD' if kwargs.get('expires_at') else 'GTC',
                        'positionFill': 'DEFAULT'
                    }
                }
                if kwargs.get('expires_at'):
                    order_body['order']['gtdTime'] = str(kwargs['expires_at'])
            else:
                return {'success': False, 'error': f'Unsupported order type: {order_type}'}

            if stop_loss is not None:
                precision = get_price_precision(symbol)
                order_body['order']['stopLossOnFill'] = {
                    'price': str(round(stop_loss, precision)),
                    'timeInForce': 'GTC'
                }
            if take_profit is not None:
                precision = get_price_precision(symbol)
                order_body['order']['takeProfitOnFill'] = {
                    'price': str(round(take_profit, precision))
                }

            url = f"{self.base_url}/v3/accounts/{self.account_id}/orders"
            response = self.session.post(url, json=order_body)
            response.raise_for_status()
            data = response.json()

            if 'orderFillTransaction' in data:
                fill = data['orderFillTransaction']
                return {
                    'success': True,
                    'order_id': fill.get('id'),
                    'status': OrderStatus.FILLED,
                    'filled_quantity': abs(float(fill.get('units', 0))),
                    'price': float(fill.get('price', 0)),
                    'symbol': symbol
                }
            elif 'orderCreateTransaction' in data:
                create = data['orderCreateTransaction']
                return {
                    'success': True,
                    'order_id': create.get('id'),
                    'status': OrderStatus.PENDING,
                    'filled_quantity': 0,
                    'price': price or 0,
                    'symbol': symbol
                }
            elif 'orderCancelTransaction' in data:
                cancel = data['orderCancelTransaction']
                return {
                    'success': True,
                    'order_id': cancel.get('orderID') or cancel.get('id'),
                    'status': OrderStatus.CANCELLED,
                    'filled_quantity': 0,
                    'price': price or 0,
                    'symbol': symbol,
                    'error': cancel.get('reason'),
                }
            else:
                return {'success': False, 'error': f'Unexpected response: {data}'}

        except requests.exceptions.HTTPError as e:
            error_body = {}
            try:
                error_body = e.response.json()
            except Exception:
                pass
            logger.error(f"OANDA order placement HTTP error: {e}, body: {error_body}")
            return {'success': False, 'error': str(e), 'details': error_body}
        except Exception as e:
            logger.error(f"Error placing OANDA order: {e}")
            return {'success': False, 'error': str(e)}

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        if not self.ensure_connected():
            return False
        try:
            url = f"{self.base_url}/v3/accounts/{self.account_id}/orders/{order_id}/cancel"
            response = self.session.put(url)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Error cancelling OANDA order {order_id}: {e}")
            return False

    def get_open_positions(self) -> List[Dict]:
        """
        Get open positions from account details.

        According to OANDA API docs: https://developer.oanda.com/rest-live-v20/account-ep/
        The account endpoint already includes positions, so we extract them from there
        instead of making a separate API call.
        """
        account = self._get_account_details()
        if not account:
            return self.cached_positions()

        def implied_price(instrument: str, entry: float, pnl_usd: float, units: float, direction: int) -> float:
            if units <= 0 or entry <= 0:
                return entry
            per_unit = pnl_usd / units
            base, _, quote = instrument.partition('_')
            # unrealizedPL is in USD; for USD-base pairs the price move is in the quote currency.
            if base == 'USD' and quote and quote != 'USD':
                denom = 1.0 - direction * per_unit
                return entry / denom if denom > 0 else entry
            return entry + direction * per_unit

        positions = []
        for pos in account.get('positions', []):
            long_units = float(pos.get('long', {}).get('units', 0))
            short_units = float(pos.get('short', {}).get('units', 0))

            if long_units != 0:
                entry_price = float(pos.get('long', {}).get('averagePrice', 0))
                unrealized_pnl = float(pos.get('long', {}).get('unrealizedPL', 0))
                quantity = abs(long_units)
                current_price = implied_price(pos['instrument'], entry_price, unrealized_pnl, quantity, 1)
                positions.append({
                    'symbol': pos['instrument'],
                    'side': 'buy',
                    'quantity': quantity,
                    'entry_price': entry_price,
                    'current_price': round(current_price, 6),
                    'market_price': round(current_price, 6),
                    'unrealized_pnl': unrealized_pnl
                })

            if short_units != 0:
                entry_price = float(pos.get('short', {}).get('averagePrice', 0))
                unrealized_pnl = float(pos.get('short', {}).get('unrealizedPL', 0))
                quantity = abs(short_units)
                current_price = implied_price(pos['instrument'], entry_price, unrealized_pnl, quantity, -1)
                positions.append({
                    'symbol': pos['instrument'],
                    'side': 'sell',
                    'quantity': quantity,
                    'entry_price': entry_price,
                    'current_price': round(current_price, 6),
                    'market_price': round(current_price, 6),
                    'unrealized_pnl': unrealized_pnl
                })

        # Enrich with stop / take-profit from open trades (positions endpoint has no SL/TP)
        try:
            by_side = self._open_trade_exits()
            for pos in positions:
                key = (pos['symbol'], pos['side'])
                extra = by_side.get(key) or {}
                if extra.get('stop_loss') is not None:
                    pos['stop_loss'] = extra['stop_loss']
                if extra.get('take_profit') is not None:
                    pos['take_profit'] = extra['take_profit']
                if extra.get('trade_id'):
                    pos['broker_trade_id'] = extra['trade_id']
                pos['raw'] = {**pos, **extra}
        except Exception as e:
            # Positions are still usable without SL/TP enrichment; this must
            # not count against the circuit or flood the log during an outage.
            logger.debug(f"Could not enrich OANDA positions with SL/TP: {e}")

        return self.cache_positions(positions)

    def _open_trade_exits(self) -> Dict:
        """Map (instrument, side) -> stop_loss / take_profit from open trades."""
        url = f"{self.base_url}/v3/accounts/{self.account_id}/openTrades"
        response = self.session.get(url, timeout=20)
        response.raise_for_status()
        out: Dict = {}
        for tr in response.json().get('trades', []) or []:
            try:
                units = float(tr.get('currentUnits') or tr.get('initialUnits') or 0)
                if units == 0:
                    continue
                side = 'buy' if units > 0 else 'sell'
                instrument = tr.get('instrument')
                sl = tr.get('stopLossOrder') or {}
                tp = tr.get('takeProfitOrder') or {}
                ts = tr.get('trailingStopLossOrder') or {}
                stop_px = None
                if sl.get('price'):
                    stop_px = float(sl['price'])
                elif ts.get('distance') is not None:
                    # trailing: approximate as current ± distance is not stored as price; skip price
                    stop_px = float(ts['price']) if ts.get('price') else None
                tp_px = float(tp['price']) if tp.get('price') else None
                out[(instrument, side)] = {
                    'stop_loss': stop_px,
                    'take_profit': tp_px,
                    'trade_id': tr.get('id'),
                    'entry_price': float(tr.get('price') or 0) or None,
                    'unrealized_pnl': float(tr.get('unrealizedPL') or 0),
                }
            except Exception:
                continue
        return out

    def modify_trade_exits(
        self,
        trade_id: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        instrument: Optional[str] = None,
    ) -> bool:
        """Update SL and/or TP on an existing OANDA trade (broker-side protection)."""
        try:
            body: Dict = {}
            precision = 5
            if instrument:
                jpy = any(x in instrument for x in ('JPY',))
                precision = 3 if jpy else 5
            if stop_loss is not None:
                body['stopLoss'] = {'price': str(round(float(stop_loss), precision)), 'timeInForce': 'GTC'}
            if take_profit is not None:
                body['takeProfit'] = {'price': str(round(float(take_profit), precision)), 'timeInForce': 'GTC'}
            if not body:
                return False
            url = f"{self.base_url}/v3/accounts/{self.account_id}/trades/{trade_id}/orders"
            response = self.session.put(url, json=body, timeout=20)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Failed to modify OANDA trade {trade_id} exits: {e}")
            return False

    def get_order_status(self, order_id: str) -> Dict:
        """Get order status."""
        if not self.read_allowed():
            return {'order_id': order_id, 'status': OrderStatus.UNKNOWN, 'filled_quantity': 0, 'price': 0.0}
        try:
            response = self.session.get(f"{self.base_url}/v3/accounts/{self.account_id}/orders/{order_id}")
            response.raise_for_status()
            data = response.json()
            order = data['order']
            state = str(order.get('state', '')).upper()
            status = {'FILLED': OrderStatus.FILLED,
                      'CANCELLED': OrderStatus.CANCELLED}.get(state, OrderStatus.PENDING)
            return {
                'order_id': order['id'],
                'status': status,
                # units is the order size, not a fill, until state=FILLED.
                'filled_quantity': abs(float(order.get('units', 0) or 0)) if status == OrderStatus.FILLED else 0,
                'price': float(order.get('price', 0.0) or 0.0)
            }
        except Exception as e:
            self.note_read_failure('OANDA order status', e)
            return {'order_id': order_id, 'status': OrderStatus.UNKNOWN, 'filled_quantity': 0, 'price': 0.0}

    def close_position(self, symbol: str, side: Optional[OrderSide] = None) -> bool:
        """Close an open position.

        side = OrderSide.BUY  → position is LONG  → close longUnits
        side = OrderSide.SELL → position is SHORT → close shortUnits
        side = None           → close both directions
        """
        if not self.ensure_connected():
            return False
        try:
            symbol = self._to_oanda_fmt(symbol)
            url = f"{self.base_url}/v3/accounts/{self.account_id}/positions/{symbol}/close"
            body = {}
            if side is None:
                # OANDA rejects (400) a close request for a side that has no units, so look up
                # which side(s) are actually open instead of asking for both.
                pos_resp = self.session.get(f"{self.base_url}/v3/accounts/{self.account_id}/positions/{symbol}")
                pos_resp.raise_for_status()
                pos = pos_resp.json().get('position', {})
                if float((pos.get('long') or {}).get('units') or 0) != 0:
                    body['longUnits'] = 'ALL'
                if float((pos.get('short') or {}).get('units') or 0) != 0:
                    body['shortUnits'] = 'ALL'
                if not body:
                    return True  # nothing open to close
            else:
                body['longUnits' if side == OrderSide.BUY else 'shortUnits'] = 'ALL'
            response = self.session.put(url, json=body)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Error closing OANDA position for {symbol}: {e}")
            return False

    def get_supported_assets(self) -> List[str]:
        """Return a sample list of supported OANDA instruments."""
        return [
            'EUR_USD', 'GBP_USD', 'USD_JPY', 'USD_CHF', 'AUD_USD',
            'USD_CAD', 'NZD_USD', 'EUR_GBP', 'EUR_JPY', 'GBP_JPY',
            'XAU_USD', 'XAG_USD', 'BCO_USD', 'WTICO_USD'
        ]

    def is_market_open(self, symbol: str) -> bool:
        """Check whether the forex market is currently open for a symbol."""
        if not self.read_allowed():
            return False
        try:
            symbol = self._to_oanda_fmt(symbol)
            url = f"{self.base_url}/v3/accounts/{self.account_id}/pricing"
            response = self.session.get(url, params={'instruments': symbol})
            response.raise_for_status()
            data = response.json()
            prices = data.get('prices', [])
            if not prices:
                return False
            status = prices[0].get('status', 'tradeable')
            tradeable = prices[0].get('tradeable', True)
            self.note_read_success()
            return tradeable and status == 'tradeable'
        except Exception as e:
            self.note_read_failure(f'OANDA market-open {symbol}', e)
            return False  # Unknown during an outage: do not trade blind

    def check_liquidity(self, symbol: str, order_size: float) -> Dict:
        """Estimate liquidity for a forex symbol."""
        try:
            is_major_pair = symbol in [
                'EUR_USD', 'USD_JPY', 'GBP_USD', 'AUD_USD',
                'USD_CAD', 'USD_CHF', 'NZD_USD'
            ]
            estimated_slippage = 1.0 if is_major_pair else 3.0
            return {
                'sufficient': True,
                'estimated_slippage_bps': estimated_slippage,
                'order_book_depth': order_size * 100,
                'reason': 'Forex market liquidity (major pair)' if is_major_pair else 'Forex market liquidity'
            }
        except Exception as e:
            return {
                'sufficient': True,
                'estimated_slippage_bps': 5.0,
                'order_book_depth': order_size * 10,
                'reason': f'Liquidity check error: {str(e)}'
            }

    # ── Abstract method implementations ─────────────────────────────────────

    def get_open_orders(self) -> List[Dict]:
        """Get all pending orders from OANDA."""
        if not self.ensure_connected() or not self.read_allowed():
            return []
        try:
            url = f"{self.base_url}/v3/accounts/{self.account_id}/orders"
            response = self.session.get(url, params={'state': 'PENDING'})
            response.raise_for_status()
            data = response.json()
            orders = []
            for order in data.get('orders', []):
                orders.append({
                    'order_id': order.get('id'),
                    'symbol': order.get('instrument'),
                    'side': 'buy' if float(order.get('units', 0)) > 0 else 'sell',
                    'quantity': abs(float(order.get('units', 0))),
                    'price': float(order.get('price', 0.0)),
                    'status': order.get('state', 'PENDING').lower(),
                    'order_type': order.get('type', 'MARKET').lower(),
                    'created_at': order.get('createTime'),
                })
            self.note_read_success()
            return orders
        except Exception as e:
            self.note_read_failure('OANDA open orders', e)
            return []

    def get_positions(self) -> List[Dict]:
        """Get open positions — delegates to get_open_positions()."""
        return self.get_open_positions()

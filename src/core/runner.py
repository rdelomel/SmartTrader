"""Process entry point for the v2 engine: brokers + live engine + dashboard."""

import logging
import os
import signal
import threading
import time

import yaml

from .config_v2 import config_dir, config_paths, is_v2_dir, load_config_set
from .live_engine import LiveEngine
from .live_engine_v2 import LiveEngineV2

log = logging.getLogger('smarttrader.v2')


RECONNECT_EVERY_SECONDS = int(os.getenv('BROKER_RECONNECT_SECONDS', '300'))
BROKER_ENV = (('oanda', 'OANDA_API_KEY'), ('alpaca', 'ALPACA_API_KEY'))


def configured_brokers() -> list:
    return [name for name, var in BROKER_ENV if os.getenv(var)]


def broker_mode(name: str, env=None) -> str:
    """'live' or 'paper' from environment configuration alone."""
    env = os.environ if env is None else env
    if name == 'oanda':
        return 'paper' if env.get('OANDA_ENVIRONMENT', 'practice') == 'practice' else 'live'
    if name == 'alpaca':
        base_url = env.get('ALPACA_BASE_URL', '')
        return 'paper' if (not base_url or 'paper' in base_url.lower()) else 'live'
    return 'paper'


def legacy_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get('SMARTTRADER_ENGINE', 'v2').lower() == 'v1'
            or env.get('ENABLE_LEGACY_ENGINE', '').lower() == 'true')


def assert_live_armed(name: str, account_id=None, env=None) -> str:
    """Live-trading arming gate (issue #12).

    Paper always passes. Live requires ENABLE_LIVE_TRADING=true AND the
    account ID on LIVE_ACCOUNT_ALLOWLIST, and refuses if the legacy engine
    is enabled. Returns the mode. Raises SystemExit when live is not armed.
    """
    env = os.environ if env is None else env
    mode = broker_mode(name, env)
    masked = ('***' + str(account_id)[-4:]) if account_id else '(unknown)'
    log.info('broker %s mode=%s account=%s', name, mode.upper(), masked)
    if mode != 'live':
        return mode
    if legacy_enabled(env):
        raise SystemExit(f'{name}: refusing LIVE trading while legacy engine is enabled')
    if env.get('ENABLE_LIVE_TRADING', '').lower() != 'true':
        raise SystemExit(f'{name}: LIVE endpoint configured but ENABLE_LIVE_TRADING is not true; refusing to start')
    allowlist = {a.strip() for a in env.get('LIVE_ACCOUNT_ALLOWLIST', '').split(',') if a.strip()}
    if not account_id or str(account_id) not in allowlist:
        raise SystemExit(f'{name}: live account {masked} is not on LIVE_ACCOUNT_ALLOWLIST; refusing to start')
    log.warning('broker %s LIVE trading ARMED for account %s', name, masked)
    return mode


def connect_broker(name: str):
    """Build and connect one broker from the environment; None if it fails."""
    if name == 'oanda':
        from ..data.brokers.oanda_api import OANDABroker

        account_id = os.getenv('OANDA_ACCOUNT_ID', '').strip()
        b = OANDABroker(os.getenv('OANDA_API_KEY'),
                        account_id=None if not account_id or account_id.startswith('#') else account_id,
                        testnet=os.getenv('OANDA_ENVIRONMENT', 'practice') == 'practice')
    elif name == 'alpaca':
        from ..data.brokers.alpaca_api import AlpacaBroker

        base_url = os.getenv('ALPACA_BASE_URL', '')
        b = AlpacaBroker(os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_API_SECRET'),
                         testnet='paper' in base_url.lower() if base_url else True)
    else:
        return None
    # Arming gate before connecting live; account ID from env where known.
    env_account = os.getenv('OANDA_ACCOUNT_ID') if name == 'oanda' else os.getenv('ALPACA_ACCOUNT_ID')
    assert_live_armed(name, env_account)
    if not b.connect():
        return None
    if broker_mode(name) == 'live':
        # Re-check with the broker-reported account ID.
        reported = None
        try:
            reported = (b.get_account_balance() or {}).get('account_id')
        except Exception:
            pass
        assert_live_armed(name, reported or env_account)
    return b


def build_brokers() -> dict:
    brokers = {}
    for name in configured_brokers():
        b = connect_broker(name)
        if b:
            brokers[name] = b
        else:
            log.error('%s connection failed; its markets are disabled until it reconnects '
                      '(retrying every %ss)', name, RECONNECT_EVERY_SECONDS)
    return brokers


def _reconnect_missing(engine, brokers) -> None:
    for name in configured_brokers():
        if name in brokers:
            continue
        b = connect_broker(name)
        if b:
            engine.add_broker(name, b)
            log.info('%s reconnected; markets re-enabled', name)


def _start_dashboard(storage, brokers):
    import uvicorn

    from ..monitoring.dashboard import create_dashboard_app

    trading_config = {}
    path = os.path.join('config', 'trading_config.yaml')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            trading_config = yaml.safe_load(f) or {}
    app = create_dashboard_app(storage=storage, brokers=brokers, trading_config=trading_config)
    port = int(os.getenv('PORT', 8000))
    threading.Thread(target=lambda: uvicorn.run(app, host='0.0.0.0', port=port, log_level='warning'),
                     daemon=True).start()
    return app


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    # urllib3 logs a WARNING for every retry attempt; during a broker outage
    # that is most of the log. Broker clients log the failure itself once,
    # throttled, with the circuit-breaker state (see base_broker).
    logging.getLogger('urllib3.connectionpool').setLevel(logging.ERROR)
    os.makedirs('data', exist_ok=True)

    brokers = build_brokers()
    if not brokers:
        raise SystemExit('No broker could be connected; set OANDA_* and/or ALPACA_* environment variables')

    storage = None
    try:
        from ..data.data_storage import DataStorage

        storage = DataStorage()
    except Exception as e:
        log.error('Trade storage unavailable (%s); dashboard history disabled', e)

    cfg_dir = config_dir()
    raw_cfg_dir = os.getenv('SMARTTRADER_CONFIG_DIR', '').strip()
    if raw_cfg_dir and not os.path.isdir(cfg_dir):
        # An explicitly configured directory that does not exist must never
        # silently fall back to the frozen v1 portfolio.
        raise SystemExit(
            f'SMARTTRADER_CONFIG_DIR={raw_cfg_dir!r} resolved to {cfg_dir!r}, '
            'which is not a directory; refusing to fall back to v1 config. '
            'Use config/v2 for the v2 portfolio, or unset the variable for v1.')
    if is_v2_dir(cfg_dir):
        _live, limits, space, warnings = load_config_set(cfg_dir)
        for w in warnings:
            log.warning('v2 config: %s', w)
        engine = LiveEngineV2(brokers, storage=storage,
                              config_path=config_paths(cfg_dir)['live_strategy'],
                              limits=limits, space=space)
        log.info('SmartTrader V2 config active from %s (paper unless live armed separately)', cfg_dir)
    else:
        engine = LiveEngine(brokers, storage=storage)
        log.info('SmartTrader V1 config active from %s (SMARTTRADER_CONFIG_DIR=%r)',
                 cfg_dir, raw_cfg_dir or None)
    app = _start_dashboard(storage, brokers)
    log.info('SmartTrader %s engine started with brokers: %s',
             'v2' if is_v2_dir(cfg_dir) else 'v1', ', '.join(brokers))

    running = {'on': True}

    def _stop(*_):
        running['on'] = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    interval = int(os.getenv('ENGINE_INTERVAL_SECONDS', '60'))
    last_reconnect = time.time()
    while running['on']:
        if time.time() - last_reconnect >= RECONNECT_EVERY_SECONDS:
            last_reconnect = time.time()
            try:
                _reconnect_missing(engine, brokers)
            except Exception:
                log.exception('broker reconnect failed')
        try:
            status = engine.run_once()
            try:
                from .integrity_sync import sync_broker_only_to_storage
                sync_broker_only_to_storage(engine)
            except Exception:
                log.exception('integrity sync failed')
            app.update_dashboard_data({'skip_counters': dict(engine.state.counters), 'engine_status': status})
        except Exception:
            log.exception('engine loop error')
        for _ in range(interval):
            if not running['on']:
                break
            time.sleep(1)
    log.info('SmartTrader %s engine stopped', 'v2' if is_v2_dir(cfg_dir) else 'v1')

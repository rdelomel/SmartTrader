"""SmartTrader v2 config selection + strict validation.

Default remains v1 ``config/`` so NAS behaviour is unchanged. Set
SMARTTRADER_CONFIG_DIR=config/v2 to run the v2 portfolio. Frozen v1 files
(config/*.yaml, live_engine.py, risk_governor.py) are never modified by v2.
"""
import os
from typing import Dict, List, Tuple

import yaml

ENV_VAR = 'SMARTTRADER_CONFIG_DIR'
DEFAULT_CONFIG_DIR = 'config'

KNOWN_LIMIT_KEYS = {'version', 'account', 'per_trade', 'portfolio',
                    'strategy_acceptance', 'holdout', 'execution',
                    'entry_controls', 'allocation'}
KNOWN_STRATEGY_KEYS = {'symbol', 'asset_class', 'strategy', 'timeframe',
                       'params', 'risk_pct', 'allow_short', 'probation', 'oos'}


def _resolve_case_insensitive(path: str) -> str:
    """Return `path` with each component matched to its on-disk casing.

    Linux paths are case-sensitive, so SMARTTRADER_CONFIG_DIR=config/V2
    does not name the config/v2 directory. Worse, the runner used to treat
    any non-'v2' basename as v1, so that one capital letter silently ran
    the frozen v1 portfolio instead of failing. Resolve each component
    against the filesystem so a casing typo still finds the real directory;
    a path with no case-insensitive match is returned unchanged so the
    caller can fail loudly on it.
    """
    parts = os.path.normpath(path).split(os.sep)
    resolved = os.sep if os.path.isabs(path) else ''
    for part in parts:
        if part in ('', '.'):
            continue
        candidate = os.path.join(resolved, part) if resolved else part
        if os.path.exists(candidate):
            resolved = candidate
            continue
        parent = resolved or '.'
        try:
            match = next((name for name in os.listdir(parent)
                          if name.lower() == part.lower()), None)
        except OSError:
            match = None
        if match is None:
            return path
        resolved = os.path.join(resolved, match) if resolved else match
    return resolved or path


def config_dir(env=None) -> str:
    env = os.environ if env is None else env
    raw = env.get(ENV_VAR, '').strip()
    if not raw:
        return DEFAULT_CONFIG_DIR
    return _resolve_case_insensitive(raw)


def is_v2_dir(path: str) -> bool:
    return os.path.basename(os.path.normpath(path)).lower() == 'v2'


def config_paths(directory: str = None) -> Dict[str, str]:
    d = directory or config_dir()
    return {name: os.path.join(d, f'{name}.yaml')
            for name in ('live_strategy', 'risk_limits', 'strategy_space')}


def load_yaml(path: str) -> Dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def validate_limits(limits: Dict) -> List[str]:
    """Fail-closed checks; returns warnings. Raises ValueError on hard errors."""
    unknown = set(limits) - KNOWN_LIMIT_KEYS
    if unknown:
        raise ValueError(f'unknown risk_limits keys: {sorted(unknown)}')
    acct, pt, pf = limits['account'], limits['per_trade'], limits['portfolio']
    if not (0 < acct['drawdown_derisk_start_pct'] < acct['max_drawdown_halt_pct']):
        raise ValueError('require 0 < drawdown_derisk_start_pct < max_drawdown_halt_pct')
    if acct['daily_loss_pause_pct'] <= 0 or acct['weekly_loss_pause_pct'] <= 0:
        raise ValueError('loss pauses must be positive')
    if not (0 < pt['min_risk_pct'] <= pt['max_risk_pct']):
        raise ValueError('require 0 < min_risk_pct <= max_risk_pct')
    if pf['max_open_risk_pct'] <= 0 or pf['max_positions'] <= 0:
        raise ValueError('portfolio caps must be positive')
    for ac, lev in pf['max_leverage'].items():
        if lev <= 0:
            raise ValueError(f'max_leverage[{ac}] must be positive')
    mult = limits.get('allocation', {}).get('probation_risk_multiplier', 1.0)
    if not (0 < mult <= 1):
        raise ValueError('probation_risk_multiplier must be in (0, 1]')
    return []


def validate_v2(live: Dict, limits: Dict, space: Dict) -> List[str]:
    """Strict v2 validation. Returns gate warnings (not hard errors)."""
    warnings = validate_limits(limits)
    strategies = live.get('strategies') or []
    if not strategies:
        raise ValueError('no strategies in live config')
    symbols = [s['symbol'] for s in strategies]
    dupes = {s for s in symbols if symbols.count(s) > 1}
    if dupes:
        raise ValueError(f'duplicate symbols: {sorted(dupes)}')
    gates = limits.get('strategy_acceptance', {})
    caps = limits['portfolio'].get('max_single_strategy_risk_pct', {})
    for s in strategies:
        unknown = set(s) - KNOWN_STRATEGY_KEYS
        if unknown:
            raise ValueError(f"{s['symbol']}: unknown keys {sorted(unknown)}")
        cap = caps.get(s['symbol'], caps.get('default', limits['per_trade']['max_risk_pct']))
        if not (0 < s['risk_pct'] <= cap):
            raise ValueError(f"{s['symbol']} risk {s['risk_pct']}% exceeds cap {cap}%")
        oos = s.get('oos') or {}
        fails = []
        if oos.get('trades', 0) < gates.get('min_oos_trades', 0):
            fails.append('trades')
        if oos.get('expectancy_r', 0) < gates.get('min_oos_expectancy_r', 0):
            fails.append('expectancy')
        if oos.get('pct_profitable_folds', 0) < gates.get('min_pct_profitable_folds', 0) * 100:
            fails.append('folds')
        if fails:
            warnings.append(f"{s['symbol']} below acceptance gates ({', '.join(fails)})"
                            + ('; on probation' if s.get('probation') else '; NOT on probation'))
            # Hard rule: multiple gate failures, or too few trades to judge,
            # must be on probation. A single marginal failure warns only.
            if not s.get('probation') and (len(fails) >= 2 or 'trades' in fails):
                raise ValueError(f"{s['symbol']} fails gates {fails} but is not on probation")
    return warnings


def effective_risk_pct(strategy: Dict, limits: Dict) -> float:
    mult = limits.get('allocation', {}).get('probation_risk_multiplier', 1.0)
    return strategy['risk_pct'] * (mult if strategy.get('probation') else 1.0)


def load_config_set(directory: str = None) -> Tuple[Dict, Dict, Dict, List[str]]:
    paths = config_paths(directory)
    live, limits, space = (load_yaml(paths[k]) for k in
                           ('live_strategy', 'risk_limits', 'strategy_space'))
    warnings = validate_v2(live, limits, space) if is_v2_dir(directory or config_dir()) else []
    return live, limits, space, warnings

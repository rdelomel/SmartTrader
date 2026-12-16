"""Dynamic universe scanner for SmartTrader v2.

Daily review: rank a broad candidate universe by trend, volatility quality
and liquidity proxy, with an optional news-sentiment tilt (pluggable
provider, default off, weight capped at 15% — news is a filter/tilt, never
an entry trigger). Select top N with hysteresis + turnover limits so the
universe rotates slowly. Newly selected symbols enter on probation (half
risk, enforced by LiveEngineV2). Every selection is audit-logged with its
rationale. No paid APIs, no paywalled-news scraping.
"""
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

MAX_NEWS_WEIGHT = 0.15
AUDIT_LOG = os.path.join('data', 'universe_selection.jsonl')

# Generic, non-optimised parameters for newly rotated symbols. Deliberately
# plain (no per-symbol fitting = no fresh selection bias); probation risk
# applies until forward evidence exists.
TEMPLATE = {
    'forex': ('donchian_trend', '4h', {'entry_n': 42, 'exit_n': 12, 'stop_atr': 3.5,
                                       'trail_atr': 2.0, 'trend_ema': 100}, 0.50, True),
    'metals': ('donchian_trend', '4h', {'entry_n': 42, 'exit_n': 12, 'stop_atr': 3.5,
                                        'trail_atr': 2.0, 'trend_ema': 100}, 0.50, True),
    'crypto': ('donchian_trend', '1d', {'entry_n': 42, 'exit_n': 12, 'stop_atr': 3.5,
                                        'trail_atr': 2.0, 'trend_ema': 100}, 0.50, False),
    'stocks': ('donchian_trend', '1d', {'entry_n': 42, 'exit_n': 12, 'stop_atr': 3.5,
                                        'trail_atr': 2.0, 'trend_ema': 100}, 0.60, False),
}


@dataclass
class CandidateScore:
    symbol: str
    asset_class: str
    score: float
    trend: float
    volatility_quality: float
    liquidity: float
    news_tilt: float
    rationale: str


def _ema(s: pd.Series, n: int) -> float:
    return float(s.ewm(span=n, adjust=False).mean().iloc[-1])


def score_candidate(symbol: str, asset_class: str, df: pd.DataFrame,
                    news_tilt: float = 0.0, news_weight: float = 0.0) -> Optional[CandidateScore]:
    """Score 0..1-ish. Returns None on insufficient data."""
    if df is None or len(df) < 220 or 'close' not in df:
        return None
    close = df['close'].astype(float)
    # Trend: price vs EMA50/EMA200 + 3-month momentum, squashed to 0..1.
    trend_raw = ((close.iloc[-1] / _ema(close, 50) - 1) * 4
                 + (close.iloc[-1] / _ema(close, 200) - 1) * 2
                 + (close.iloc[-1] / close.iloc[-63] - 1))
    trend = 1 / (1 + math.exp(-trend_raw * 3))
    # Volatility quality: ATR% sweet spot ~0.5-2.5%/day; penalise dead/wild.
    tr = pd.concat([df['high'] - df['low'],
                    (df['high'] - close.shift()).abs(),
                    (df['low'] - close.shift()).abs()], axis=1).max(axis=1)
    atr_pct = float(tr.rolling(14).mean().iloc[-1] / close.iloc[-1] * 100)
    vol_q = math.exp(-((math.log(max(atr_pct, 0.01)) - math.log(1.2)) ** 2) / 1.2)
    # Liquidity proxy: median dollar volume (FX/metals volume is tick-based,
    # so treat presence of volume as adequate and rank within class only).
    if 'volume' in df and float(df['volume'].median() or 0) > 0:
        dollar_vol = float((close * df['volume'].astype(float)).median())
        liquidity = min(1.0, max(0.0, (math.log10(max(dollar_vol, 1)) - 6) / 4))
        if asset_class in ('forex', 'metals'):
            liquidity = max(liquidity, 0.7)
    else:
        liquidity = 0.5
    weight = min(max(news_weight, 0.0), MAX_NEWS_WEIGHT)
    tilt = max(-1.0, min(1.0, news_tilt))
    base = 0.55 * trend + 0.25 * vol_q + 0.20 * liquidity
    score = (1 - weight) * base + weight * (0.5 + 0.5 * tilt)
    rationale = (f'trend {trend:.2f}, vol-quality {vol_q:.2f} (ATR {atr_pct:.2f}%), '
                 f'liquidity {liquidity:.2f}, news tilt {tilt:+.2f} at weight {weight:.2f}')
    return CandidateScore(symbol, asset_class, round(score, 4), round(trend, 4),
                          round(vol_q, 4), round(liquidity, 4), tilt, rationale)


def normalise_liquidity(scores: List[CandidateScore],
                        news_weight: float = 0.0) -> List[CandidateScore]:
    """Rank liquidity as a percentile WITHIN each asset class.

    Raw dollar-volume favours mega-cap stocks/ETFs over FX crosses (tick
    volume) and smaller crypto, which would quietly turn the scanner into a
    stocks-only picker as the universe widens. Percentile-within-class keeps
    liquidity a tie-breaker inside a class, not a class selector. Score is
    recomputed with the same weights/news cap as score_candidate.
    """
    weight = min(max(news_weight, 0.0), MAX_NEWS_WEIGHT)
    by_class: Dict[str, List[CandidateScore]] = {}
    for s in scores:
        by_class.setdefault(s.asset_class, []).append(s)
    for group in by_class.values():
        ordered = sorted(group, key=lambda s: s.liquidity)
        for i, s in enumerate(ordered):
            pct = 0.5 if len(ordered) == 1 else i / (len(ordered) - 1)
            base = 0.55 * s.trend + 0.25 * s.volatility_quality + 0.20 * pct
            s.score = round((1 - weight) * base
                            + weight * (0.5 + 0.5 * s.news_tilt), 4)
            s.liquidity = round(pct, 4)
            s.rationale += f'; liquidity pct-in-class {pct:.2f}'
    return scores


def select_universe(scores: List[CandidateScore], current: List[str], top_n: int = 8,
                    max_turnover: int = 2, incumbent_bonus: float = 0.05) -> Dict:
    """Top-N with hysteresis: incumbents get a bonus; at most max_turnover
    swaps per day so the universe rotates, not churns."""
    ranked = sorted(scores, key=lambda s: s.score + (incumbent_bonus if s.symbol in current else 0),
                    reverse=True)
    desired = [s.symbol for s in ranked[:top_n]]
    keep = [s for s in current if s in desired]
    # Fill remaining slots: prefer desired newcomers, but cap swaps.
    slots = top_n - len(keep)
    newcomers = [s for s in desired if s not in current][:min(slots, max_turnover)]
    selected = keep + newcomers
    # If turnover cap left slots empty, retain best-ranked incumbents.
    if len(selected) < top_n:
        for s in ranked:
            if s.symbol in current and s.symbol not in selected:
                selected.append(s.symbol)
            if len(selected) >= top_n:
                break
    by_symbol = {s.symbol: s for s in scores}
    return {'selected': selected,
            'added': [s for s in selected if s not in current],
            'removed': [s for s in current if s not in selected],
            'scores': [asdict(by_symbol[s]) for s in selected if s in by_symbol],
            'ranked': [asdict(s) for s in ranked]}


def build_live_entries(selection: Dict, existing: List[Dict]) -> List[Dict]:
    """Live-config entries for the selection. Incumbents keep their entry
    (params/risk/probation); newcomers get template params + probation."""
    by_symbol = {e['symbol']: e for e in existing}
    score_by = {s['symbol']: s for s in selection['scores']}
    entries = []
    for symbol in selection['selected']:
        if symbol in by_symbol:
            entries.append(by_symbol[symbol])
            continue
        ac = score_by[symbol]['asset_class']
        strategy, tf, params, risk, allow_short = TEMPLATE[ac]
        entries.append({'symbol': symbol, 'asset_class': ac, 'strategy': strategy,
                        'timeframe': tf, 'params': dict(params), 'risk_pct': risk,
                        'allow_short': allow_short, 'probation': True,
                        'oos': {'trades': 0, 'expectancy_r': 0.0,
                                'pct_profitable_folds': 0.0}})
    return entries


def run_daily_scan(provider, space: Dict, current: List[str],
                   news_provider: Optional[Callable[[str], float]] = None,
                   audit_log: str = AUDIT_LOG, now: Optional[datetime] = None) -> Dict:
    """Score every candidate via provider.load(symbol, class, '1d', years)."""
    cfg = space.get('dynamic_universe', {})
    scores = []
    for asset_class, symbols in (cfg.get('candidates') or {}).items():
        for symbol in symbols:
            try:
                df = provider.load(symbol, asset_class, '1d', 2.0)
            except Exception:
                continue
            tilt = 0.0
            if news_provider is not None:
                try:
                    tilt = float(news_provider(symbol))
                except Exception:
                    tilt = 0.0
            scored = score_candidate(symbol, asset_class, df, tilt,
                                     float(cfg.get('news_weight', 0.0)) if news_provider else 0.0)
            if scored:
                scores.append(scored)
    scores = normalise_liquidity(
        scores, float(cfg.get('news_weight', 0.0)) if news_provider else 0.0)
    selection = select_universe(scores, current, int(cfg.get('top_n', 8)),
                                int(cfg.get('max_turnover_per_day', 2)),
                                float(cfg.get('incumbent_bonus', 0.05)))
    record = {'at': (now or datetime.now(timezone.utc)).isoformat(timespec='seconds'),
              'current': current, 'selected': selection['selected'],
              'added': selection['added'], 'removed': selection['removed'],
              'scores': selection['scores'],
              'news_provider': 'configured' if news_provider else 'none'}
    if audit_log:
        os.makedirs(os.path.dirname(audit_log) or '.', exist_ok=True)
        with open(audit_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')
    selection['audit'] = record
    return selection

import numpy as np
import pandas as pd
import pytest

from src.core.universe_scanner import (build_live_entries, run_daily_scan,
                                       score_candidate, select_universe)


def _df(trend=0.001, vol=0.01, n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(trend, vol, n)))
    return pd.DataFrame({'open': close, 'high': close * 1.005, 'low': close * 0.995,
                         'close': close, 'volume': np.full(n, 5e6)})


def test_score_prefers_uptrend_and_caps_news():
    up = score_candidate('AAA', 'stocks', _df(0.002, seed=2))
    down = score_candidate('BBB', 'stocks', _df(-0.002, seed=3))
    assert up.score > down.score
    hyped = score_candidate('BBB', 'stocks', _df(-0.002, seed=3),
                            news_tilt=1.0, news_weight=0.9)  # capped at 0.15
    assert hyped.score - down.score < 0.16
    assert score_candidate('X', 'stocks', _df(n=50)) is None


def test_selection_hysteresis_and_turnover_cap():
    scores = [score_candidate(s, 'stocks', _df(0.002 - i * 0.0005, seed=10 + i))
              for i, s in enumerate(['A', 'B', 'C', 'D', 'E', 'F'])]
    sel = select_universe(scores, current=['E', 'F'], top_n=3, max_turnover=1)
    assert len(sel['selected']) == 3
    assert len(sel['added']) <= 1


def test_newcomers_enter_on_probation():
    scores = [score_candidate('NVDA', 'stocks', _df(seed=5)),
              score_candidate('EUR_USD', 'forex', _df(seed=6))]
    sel = select_universe(scores, current=[], top_n=2)
    entries = build_live_entries(sel, existing=[])
    assert all(e['probation'] for e in entries)
    assert {e['symbol'] for e in entries} == {'NVDA', 'EUR_USD'}


def test_daily_scan_audit_log(tmp_path):
    class Provider:
        def load(self, symbol, asset_class, timeframe, years):
            return _df(0.001 if symbol == 'AAA' else -0.001, seed=hash(symbol) % 99)
    space = {'dynamic_universe': {'top_n': 2, 'max_turnover_per_day': 2,
             'candidates': {'stocks': ['AAA', 'BBB', 'CCC']}}}
    log = str(tmp_path / 'audit.jsonl')
    sel = run_daily_scan(Provider(), space, current=['BBB'], audit_log=log)
    assert 'AAA' in sel['selected']
    assert open(log).read().count('\n') == 1


def test_liquidity_normalised_within_class():
    from src.core.universe_scanner import CandidateScore, normalise_liquidity
    def cs(sym, ac, liq):
        return CandidateScore(sym, ac, 0.0, 0.5, 0.5, liq, 0.0, 'r')
    scores = [cs('SPY', 'stocks', 1.0), cs('NEE', 'stocks', 0.6),
              cs('EUR_USD', 'forex', 0.7), cs('USD_SEK', 'forex', 0.7)]
    normalise_liquidity(scores)
    by = {s.symbol: s for s in scores}
    assert by['SPY'].liquidity == 1.0 and by['NEE'].liquidity == 0.0
    # Equal raw FX liquidity -> percentiles 0/1, not a class-wide penalty.
    assert {by['EUR_USD'].liquidity, by['USD_SEK'].liquidity} == {0.0, 1.0}


def test_v2_candidate_universe_expanded_and_clean():
    import yaml
    space = yaml.safe_load(open('config/v2/strategy_space.yaml'))
    du = space['dynamic_universe']
    assert du['top_n'] == 8 and du['max_turnover_per_day'] == 2
    cand = du['candidates']
    counts = {k: len(v) for k, v in cand.items()}
    assert counts == {'forex': 22, 'metals': 2, 'crypto': 8, 'stocks': 60}
    all_syms = [s for v in cand.values() for s in v]
    assert len(all_syms) == len(set(all_syms)) == 92
    for etf in ('IWM', 'DIA', 'XLU', 'XLE', 'GLD', 'USO', 'TLT'):
        assert etf in cand['stocks']
    assert {'NEE', 'DUK', 'SO'} <= set(cand['stocks'])  # utilities

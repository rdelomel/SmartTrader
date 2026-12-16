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

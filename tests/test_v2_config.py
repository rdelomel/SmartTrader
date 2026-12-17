import copy
import os

import pytest

from src.core.config_v2 import (config_dir, effective_risk_pct, is_v2_dir,
                                load_config_set, validate_limits, validate_v2)
from src.core.governor_v2 import RiskGovernorV2
from src.core.risk_governor import OpenPosition, TradeProposal

V2 = os.path.join('config', 'v2')


def _set():
    return load_config_set(V2)


def test_default_config_dir_is_v1():
    assert config_dir({}) == 'config'
    assert not is_v2_dir('config')
    assert config_dir({'SMARTTRADER_CONFIG_DIR': 'config/v2'}) == 'config/v2'
    assert is_v2_dir('config/v2')


def test_config_dir_casing_typo_still_selects_v2():
    # Regression, 17 Dec 2026: the NAS .env had config/V2 (capital V).
    # is_v2_dir was case-sensitive, so the runner silently fell back to the
    # frozen v1 portfolio and the v2 engine never ran.
    assert config_dir({'SMARTTRADER_CONFIG_DIR': 'config/V2'}) == os.path.join('config', 'v2')
    assert is_v2_dir('config/V2')
    assert is_v2_dir(os.path.join('config', 'v2') + os.sep)


def test_config_dir_unknown_path_returned_unchanged_for_loud_failure():
    # No case-insensitive match: return as given so the runner's
    # isdir check refuses to start instead of falling back to v1.
    assert config_dir({'SMARTTRADER_CONFIG_DIR': 'config/v9'}) == 'config/v9'


def test_v2_configs_load_and_warn_on_gates():
    live, limits, space, warnings = _set()
    assert limits['account']['max_drawdown_halt_pct'] == 5.0
    assert limits['account']['drawdown_derisk_start_pct'] == 3.5
    assert any('AUD_USD' in w for w in warnings)
    eff = sum(effective_risk_pct(s, limits) for s in live['strategies'])
    assert eff == pytest.approx(3.75)
    gold = next(s for s in live['strategies'] if s['symbol'] == 'XAU_USD')
    assert gold['risk_pct'] <= 0.70


def test_probation_effective_risk_halved():
    live, limits, _, _ = _set()
    aud = next(s for s in live['strategies'] if s['symbol'] == 'AUD_USD')
    assert aud['probation'] and effective_risk_pct(aud, limits) == pytest.approx(0.225)


def test_validation_rejects_duplicates_unknown_and_bad_halt():
    live, limits, space, _ = _set()
    bad = copy.deepcopy(live); bad['strategies'].append(dict(bad['strategies'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        validate_v2(bad, limits, space)
    bad = copy.deepcopy(live); bad['strategies'][0]['surprise'] = 1
    with pytest.raises(ValueError, match='unknown'):
        validate_v2(bad, limits, space)
    bad_limits = copy.deepcopy(limits)
    bad_limits['account']['drawdown_derisk_start_pct'] = 5.0
    with pytest.raises(ValueError, match='derisk'):
        validate_limits(bad_limits)


def test_gate_failure_off_probation_rejected():
    live, limits, space, _ = _set()
    bad = copy.deepcopy(live)
    next(s for s in bad['strategies'] if s['symbol'] == 'AUD_USD')['probation'] = False
    with pytest.raises(ValueError, match='not on probation'):
        validate_v2(bad, limits, space)


def test_governor_v2_currency_direction_cap_cuts_risk(tmp_path):
    _, limits, _, _ = _set()
    gov = RiskGovernorV2(limits, state_path=str(tmp_path / 's.json'))
    gov.update_equity(100_000)
    # Long AUD_USD = short USD; existing short-USD risk already 1.6%.
    open_pos = [OpenPosition('NZD_USD', 'forex', 1, 0.8),
                OpenPosition('XAU_USD', 'metals', 1, 0.8)]
    d = gov.approve(TradeProposal('AUD_USD', 'forex', 1, 0.65, 0.64, 0.4),
                    open_pos, 100_000)
    assert d.approved and d.risk_pct == pytest.approx(0.15, abs=0.01)
    assert any('direction cap' in r for r in d.reasons)


def test_governor_v2_combined_usd_equity_cap(tmp_path):
    _, limits, _, _ = _set()
    gov = RiskGovernorV2(limits, state_path=str(tmp_path / 's.json'))
    gov.update_equity(100_000)
    open_pos = [OpenPosition('AAPL', 'stocks', 1, 0.85),
                OpenPosition('NVDA', 'stocks', 1, 0.9),
                OpenPosition('XAU_USD', 'metals', 1, 0.7)]
    d = gov.approve(TradeProposal('MSFT', 'stocks', 1, 400.0, 380.0, 0.8),
                    open_pos, 100_000)
    # Gross would be 3.25 > 3.0 cap, so risk cut to ~0.55 (open-risk cap
    # 4.0 and count cap 3 may also bind; assert the combined cap applied).
    assert d.approved and d.risk_pct <= 0.56

"""UI refresh guards: hierarchy panels present, JS bindings preserved."""
from src.monitoring.dashboard import _generate_unified_dashboard_html


def _html():
    return _generate_unified_dashboard_html({
        'general': {'net_profit': 10.0, 'win_rate': 50.0, 'total_trades': 2,
                    'profit_factor': 1.2},
        'periods': {}, 'advanced': {}, 'last_trade_at': '2026-11-30',
    })


def test_dashboard_ui_panels_and_hierarchy():
    html = _html()
    assert 'SmartTrader - Unified Dashboard' in html
    assert 'Trading overview' in html
    assert 'Holdout status' in html
    assert '2026-12-16' in html
    assert 'Insufficient data' in html
    assert 'Execution cost drift' in html
    assert 'id="costDriftBody"' in html
    assert '/api/cost_drift?weeks=8' in html


def test_dashboard_ui_preserves_js_bindings():
    html = _html()
    for element_id in ('mode-pill', 'mode-label', 'lastUpdate', 'staleBanner',
                       'staleBannerText', 'mEquity', 'mBalance', 'mPF',
                       'posBody', 'posCards', 'posCount', 'miniChart',
                       'tradesBody', 'skipBody', 'importedBanner',
                       'rptEquityChart', 'rptMonthlyChart',
                       'tab-dashboard', 'tab-reports'):
        assert f'id="{element_id}"' in html, element_id

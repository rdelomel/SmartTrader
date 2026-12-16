"""V2 live engine: probation multiplier enforced + v2 governor.

Subclasses the frozen v1 LiveEngine without modifying it. Probation
strategies propose risk_pct * probation_risk_multiplier; the governor's
min-risk clamp cannot raise it back because v2 min_risk_pct (0.05) sits
below every probation effective risk.
"""
import os
from typing import Dict, Optional

from .config_v2 import effective_risk_pct
from .governor_v2 import RiskGovernorV2
from .live_engine import LiveEngine


class LiveEngineV2(LiveEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Swap in the v2 governor (same state files; separate data dir is
        # the operator's responsibility when running v1 and v2 in parallel).
        self.governors = {
            name: RiskGovernorV2(self.limits, os.path.join(self.governor_dir, f'governor_state_{name}.json'))
            for name in self.brokers
        }
        self.portfolio_governor = RiskGovernorV2(
            self.limits, os.path.join(self.governor_dir, 'governor_state_portfolio.json'))

    def _open(self, act: Dict, equities: Dict[str, float],
              all_broker_positions: Dict, now) -> bool:
        entry = next((s for s in self.config.get('strategies', [])
                      if s['symbol'] == act['symbol']), None)
        if entry is not None and entry.get('probation'):
            act = dict(act)
            act['risk_pct'] = effective_risk_pct(entry, self.limits)
            self._event('probation_risk_applied', symbol=act['symbol'],
                        full_risk_pct=entry['risk_pct'], effective_risk_pct=act['risk_pct'])
        return super()._open(act, equities, all_broker_positions, now)

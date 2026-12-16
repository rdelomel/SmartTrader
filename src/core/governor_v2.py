"""V2 risk governor: v1 governor + risk-based correlation caps.

Caps (from config/v2/risk_limits.yaml portfolio section):
- max_currency_direction_risk_pct: summed signed risk per currency leg.
- max_combined_usd_equity_risk_pct: gross risk of USD-leg + US-equity positions.
Excess risk is cut to fit; rejected if the remainder is below min risk.
"""
from typing import Dict, List, Optional

from .risk_governor import Decision, OpenPosition, RiskGovernor, TradeProposal, currency_legs


class RiskGovernorV2(RiskGovernor):
    def approve(self, p: TradeProposal, open_positions: List[OpenPosition],
                equity: float) -> Decision:
        decision = super().approve(p, open_positions, equity)
        if not decision.approved:
            return decision
        pf = self.limits['portfolio']
        risk = decision.risk_pct
        reasons = list(decision.reasons)

        def net_currency_risk(extra_risk: float) -> Dict[str, float]:
            net: Dict[str, float] = {}
            for o in open_positions + [OpenPosition(p.symbol, p.asset_class, p.direction, extra_risk)]:
                for leg in currency_legs(o.symbol, o.asset_class):
                    sign = -1 if leg.startswith('-') else 1
                    key = leg.lstrip('-')
                    net[key] = net.get(key, 0.0) + sign * o.direction * o.risk_pct
            return net

        cap = pf.get('max_currency_direction_risk_pct')
        if cap:
            # Only legs this proposal touches can be worsened by it.
            for leg in currency_legs(p.symbol, p.asset_class):
                key = leg.lstrip('-')
                if key in ('US_EQUITY', 'CRYPTO'):
                    continue  # handled by combined cap, not currency cap
                net = net_currency_risk(risk)[key]
                if abs(net) > cap:
                    excess = abs(net) - cap
                    risk -= excess
                    reasons.append(f'risk cut by {key} direction cap {cap}%')
        combined_cap = pf.get('max_combined_usd_equity_risk_pct')
        if combined_cap:
            def is_usd_or_equity(o) -> bool:
                legs = [l.lstrip('-') for l in currency_legs(o.symbol, o.asset_class)]
                return 'USD' in legs or 'US_EQUITY' in legs
            gross = sum(o.risk_pct for o in open_positions if is_usd_or_equity(o))
            if is_usd_or_equity(p):
                gross += risk
                if gross > combined_cap:
                    risk -= gross - combined_cap
                    reasons.append(f'risk cut by combined USD/US-equity cap {combined_cap}%')
        min_risk = self.limits['per_trade']['min_risk_pct']
        if risk < min_risk:
            return Decision(False, reasons=reasons + ['risk too small after correlation caps'])
        if risk != decision.risk_pct:
            stop_frac = abs(p.entry_price - p.stop_price) / p.entry_price
            notional = equity * (risk / 100) / stop_frac if stop_frac > 0 else 0.0
            return Decision(True, risk_pct=risk, notional=notional, reasons=reasons)
        return decision

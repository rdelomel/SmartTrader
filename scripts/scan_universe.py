#!/usr/bin/env python3
"""Daily dynamic-universe scan for SmartTrader v2 (paper).

Dry-run by default: prints the ranked selection + rationale and writes the
audit log. --apply rewrites config/v2/live_strategy.yaml (backup kept);
applying changes the v2 manifest hash, so a new judge-from date starts —
that is deliberate, not a bug.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from src.core.config_v2 import load_config_set
from src.core.data import HistoryProvider
from src.core.universe_scanner import build_live_entries, run_daily_scan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='write selected universe to config/v2/live_strategy.yaml')
    args = ap.parse_args()
    live, limits, space, warnings = load_config_set('config/v2')
    current = [s['symbol'] for s in live['strategies']]
    selection = run_daily_scan(HistoryProvider(), space, current)
    print(json.dumps({k: selection[k] for k in ('selected', 'added', 'removed')}, indent=2))
    for s in selection['scores']:
        print(f"{s['symbol']:10} {s['score']:.3f}  {s['rationale']}")
    if args.apply:
        path = 'config/v2/live_strategy.yaml'
        shutil.copy(path, path + '.bak')
        live['strategies'] = build_live_entries(selection, live['strategies'])
        live['change_explanation'] = f"Dynamic universe scan {selection['audit']['at']}: {selection['selected']}"
        with open(path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(live, f, sort_keys=False)
        print('Applied. Backup at', path + '.bak',
              '- v2 manifest hash changed; new judge-from starts today.')
    else:
        print('Dry run. Re-run with --apply to rotate the v2 universe.')


if __name__ == '__main__':
    main()

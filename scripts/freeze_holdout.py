#!/usr/bin/env python3
"""Freeze / verify the holdout manifest (issue #8).

Usage:
  python3 scripts/freeze_holdout.py                 # write config/holdout_manifest.json (today)
  python3 scripts/freeze_holdout.py --date 2026-12-16
  python3 scripts/freeze_holdout.py --verify        # check frozen files have not drifted
"""

import argparse
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.holdout import MANIFEST_PATH, verify_manifest, write_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--date', default=date.today().isoformat(), help='freeze/judge-from date (YYYY-MM-DD)')
    ap.add_argument('--judge-from', default=None)
    ap.add_argument('--manifest', default=MANIFEST_PATH)
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    if args.verify:
        result = verify_manifest(path=args.manifest)
        print(json.dumps(result, indent=2))
        return 0 if result['ok'] else 1
    manifest = write_manifest(path=args.manifest, frozen_at=args.date, judge_from=args.judge_from)
    print(f"Wrote {args.manifest}: frozen_at={manifest['frozen_at']} "
          f"judge_from={manifest['judge_from']} git_sha={manifest['git_sha']} "
          f"strategies={len(manifest['strategies'])} combined_sha256={manifest['combined_sha256']}")
    print('Also set holdout.frozen_at/judge_from in config/risk_limits.yaml to match, '
          'then re-run with --verify after any config change.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

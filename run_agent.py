"""Entry point for running the trading agent.

SMARTTRADER_ENGINE=v2 (default) runs the research-backed core in src/core.
The legacy multi-agent bot (src/main.py) is retired (issue #13): it only runs
with SMARTTRADER_ENGINE=v1 AND ENABLE_LEGACY_ENGINE=true, and its config now
defaults to signal-log mode with aggressive mode off.
"""

import sys
import os

# Add project root to path so we can import src as a package
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import and run
if __name__ == "__main__":
    if os.getenv('SMARTTRADER_ENGINE', 'v2').lower() == 'v1':
        if os.getenv('ENABLE_LEGACY_ENGINE', '').lower() != 'true':
            raise SystemExit('Legacy engine is retired; set ENABLE_LEGACY_ENGINE=true to run it (signal-log mode by default)')
        from src.main import main
    else:
        from src.core.runner import main
    main()

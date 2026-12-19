#!/usr/bin/env python3
"""Summarise the run logs: see backend/run_insights.py. Stdlib only, runs on the host too.

    python3 tools/analyse_runs.py [LOG_DIR] [--days 30] [--json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.run_insights import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

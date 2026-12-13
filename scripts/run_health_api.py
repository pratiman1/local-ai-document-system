#!/usr/bin/env python3
"""
scripts/run_health_api.py
-------------------------
Runs the pure-stdlib loopback `/api/health` and `/api/jobs/active-and-recent`
HTTP sidecar on `127.0.0.1:8502` (configurable via `LOCALAI_HEALTH_PORT`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.health_api import create_health_api_server


def main() -> int:
    port = int(os.environ.get("LOCALAI_HEALTH_PORT", "8502"))
    srv = create_health_api_server(host="127.0.0.1", port=port)
    print(f"[HEALTH-API] Listening on http://127.0.0.1:{port}/api/health", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

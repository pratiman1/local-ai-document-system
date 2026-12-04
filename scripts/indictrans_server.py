#!/usr/bin/env python3
"""
scripts/indictrans_server.py
----------------------------
Phase 19: Standalone launcher for the loopback-only IndicTrans2 OpenAI-Compatible Bridge.

Usage:
    OMP_NUM_THREADS=1 ./venv/bin/python scripts/indictrans_server.py --port 8099
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.indictrans_openai_bridge import (
    DEFAULT_BRIDGE_HOST,
    DEFAULT_BRIDGE_PORT,
    create_bridge_server,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the loopback-only IndicTrans2 OpenAI-compatible bridge (127.0.0.1)."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LOCALAI_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT))),
        help="Loopback TCP port (default: 8099).",
    )
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    server = create_bridge_server(host=DEFAULT_BRIDGE_HOST, port=args.port)
    print(f"[IndicTrans2 Bridge] Listening on http://{DEFAULT_BRIDGE_HOST}:{args.port}/v1 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[IndicTrans2 Bridge] Shutting down cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

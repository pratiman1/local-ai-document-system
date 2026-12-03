"""
uttarlipi_web/server.py
-----------------------
Lightweight, zero-dependency Python static server for running UTTARLIPI Responsive Web UI locally.

Usage:
    python3 uttarlipi_web/server.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(WEB_ROOT))
    return ThreadingHTTPServer((host, int(port)), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UTTARLIPI Responsive Offline-First Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN/server)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    args = parser.parse_args()
    srv = create_server(host=args.host, port=args.port)
    print(f"UTTARLIPI Web UI listening at http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()

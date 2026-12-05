#!/usr/bin/env python3
"""
scripts/run_microservice.py
---------------------------
Phase 21: Standalone launcher for bounded loopback microservices (`127.0.0.1`).

Examples:
    OMP_NUM_THREADS=1 ./venv/bin/python scripts/run_microservice.py --service grammar_rag --port 8092
    OMP_NUM_THREADS=1 ./venv/bin/python scripts/run_microservice.py --service ocr --port 8091
    OMP_NUM_THREADS=1 ./venv/bin/python scripts/run_microservice.py --service export --port 8093
    OMP_NUM_THREADS=1 ./venv/bin/python scripts/run_microservice.py --service translation --port 8099
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.service_mesh import create_rpc_microservice_server


def _build_handlers(service: str) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    if service == "grammar_rag":
        from services.language_grammar_checker import inspect_and_fix_page_grammar

        def _rpc_grammar(payload: Dict[str, Any]) -> Dict[str, Any]:
            return inspect_and_fix_page_grammar(
                str(payload.get("text") or ""),
                target_lang=str(payload.get("target_lang") or "eng"),
                source_text=str(payload.get("source_text") or ""),
            )

        return {"inspect_and_fix_page_grammar": _rpc_grammar}

    if service == "ocr":
        from ocr.hybrid_page_router import HybridPageRouter

        def _rpc_route_pdf(payload: Dict[str, Any]) -> Dict[str, Any]:
            router = HybridPageRouter()
            return router.route_pdf(str(payload["pdf_path"]))

        return {"route_pdf": _rpc_route_pdf}

    if service == "export":
        from exporters.layout_pdf_engine import detect_external_layout_engines

        def _rpc_detect(payload: Dict[str, Any]) -> Dict[str, Any]:
            return detect_external_layout_engines(probe_bridge=bool(payload.get("probe_bridge", False)))

        return {"detect_layout_engines": _rpc_detect}

    raise ValueError(f"Unsupported RPC microservice: '{service}'.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a bounded LocalAI loopback microservice (127.0.0.1).")
    parser.add_argument(
        "--service",
        required=True,
        choices=["ocr", "grammar_rag", "export", "translation"],
        help="Microservice to launch.",
    )
    parser.add_argument("--port", type=int, default=None, help="Loopback TCP port.")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    default_ports = {"ocr": 8091, "grammar_rag": 8092, "export": 8093, "translation": 8099}
    port = int(args.port or default_ports[args.service])

    if args.service == "translation":
        from services.indictrans_openai_bridge import create_bridge_server
        server = create_bridge_server(host="127.0.0.1", port=port)
        print(f"[Microservice:translation] Listening on http://127.0.0.1:{port}/v1 (Ctrl+C to stop)")
    else:
        handlers = _build_handlers(args.service)
        server = create_rpc_microservice_server(
            f"{args.service}_service",
            host="127.0.0.1",
            port=port,
            handlers=handlers,
        )
        print(f"[Microservice:{args.service}] Listening on http://127.0.0.1:{port}/rpc/* (Ctrl+C to stop)")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[Microservice:{args.service}] Shutting down cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

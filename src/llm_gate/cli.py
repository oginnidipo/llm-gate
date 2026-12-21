"""Command-line entrypoint: llm-gate serve|validate --config PATH."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from llm_gate import __version__
from llm_gate.config import ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-gate", description="OpenAI-compatible AI gateway.")
    parser.add_argument("--version", action="version", version=f"llm-gate {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the gateway")
    serve.add_argument("--config", "-c", required=True, help="path to the YAML config")
    serve.add_argument("--host", help="override server.host from the config")
    serve.add_argument("--port", type=int, help="override server.port from the config")

    validate = sub.add_parser("validate", help="validate a config and exit")
    validate.add_argument("--config", "-c", required=True, help="path to the YAML config")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"llm-gate: {exc}", file=sys.stderr)
        return 2

    if args.command == "validate":
        print(f"{args.config}: ok ({len(config.providers)} providers, {len(config.routes)} routes)")
        return 0

    access_log = logging.getLogger("llm_gate")
    if not access_log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        access_log.addHandler(handler)
    access_log.setLevel(config.server.log_level.upper())
    access_log.propagate = False

    import uvicorn

    from llm_gate.app import create_app

    uvicorn.run(
        create_app(config),
        host=args.host or config.server.host,
        port=args.port or config.server.port,
        log_level=config.server.log_level,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line: create API keys and run the server.

    llmops-gateway keygen --name refund-bot --team support --agent refund-bot \
        --models 'qwen2.5:*' --rpm 120 --daily-tokens 200000
    llmops-gateway serve --port 8080
"""

from __future__ import annotations

import argparse
import sys

import yaml

from .keys import generate_key, hash_key


def _keygen(args: argparse.Namespace) -> int:
    raw = generate_key()
    entry = {
        "name": args.name,
        "hash": hash_key(raw),
        "prefix": raw[:8],
        "team": args.team,
        "agent": args.agent or "",
        "models": args.models or ["*"],
        "rpm": args.rpm,
        "daily_tokens": args.daily_tokens,
        "admin": args.admin,
    }
    print("# Store this key now. The gateway keeps only its hash.", file=sys.stderr)
    print(f"# API key: {raw}", file=sys.stderr)
    print(yaml.safe_dump([entry], sort_keys=False), end="")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "llmops_gateway.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmops-gateway")
    sub = parser.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen", help="create an API key (prints a keys.yaml entry)")
    k.add_argument("--name", required=True)
    k.add_argument("--team", default="*")
    k.add_argument("--agent", default="")
    k.add_argument("--models", nargs="*", help="glob patterns, default '*'")
    k.add_argument("--rpm", type=int, default=None)
    k.add_argument("--daily-tokens", type=int, default=None)
    k.add_argument("--admin", action="store_true")
    k.set_defaults(func=_keygen)

    s = sub.add_parser("serve", help="run the gateway")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

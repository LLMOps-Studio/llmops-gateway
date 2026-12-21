"""Command line: create API keys and run the server.

    evenbeam-gateway keygen --name refund-bot --team support --agent refund-bot \
        --models 'qwen2.5:*' --rpm 120 --daily-tokens 200000
    evenbeam-gateway serve --port 8080
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import yaml

from .keys import KeyStore


class GatewayCLI:
    APP_FACTORY = "evenbeam_gateway.app:GatewayApp.create"
    DEFAULT_HOST = "0.0.0.0"
    DEFAULT_PORT = 8080

    def __init__(self) -> None:
        self.parser = self._build_parser()

    @classmethod
    def main(cls) -> int:
        """Console script entry point."""
        return cls().run()

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.parser.parse_args(argv)
        return args.handler(args)

    def keygen(self, args: argparse.Namespace) -> int:
        """Print a keys.yaml entry. The raw key goes to stderr, once."""
        raw = KeyStore.generate_key()
        entry = {
            "name": args.name,
            "hash": KeyStore.hash_key(raw),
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

    def serve(self, args: argparse.Namespace) -> int:
        import uvicorn

        uvicorn.run(
            self.APP_FACTORY,
            factory=True,
            host=args.host,
            port=args.port,
            log_level="info",
        )
        return 0

    def _build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="evenbeam-gateway")
        commands = parser.add_subparsers(dest="command", required=True)

        keygen = commands.add_parser(
            "keygen", help="create an API key (prints a keys.yaml entry)"
        )
        keygen.add_argument("--name", required=True)
        keygen.add_argument("--team", default="*")
        keygen.add_argument("--agent", default="")
        keygen.add_argument("--models", nargs="*", help="glob patterns, default '*'")
        keygen.add_argument("--rpm", type=int, default=None)
        keygen.add_argument("--daily-tokens", type=int, default=None)
        keygen.add_argument("--admin", action="store_true")
        keygen.set_defaults(handler=self.keygen)

        serve = commands.add_parser("serve", help="run the gateway")
        serve.add_argument("--host", default=self.DEFAULT_HOST)
        serve.add_argument("--port", type=int, default=self.DEFAULT_PORT)
        serve.set_defaults(handler=self.serve)
        return parser


if __name__ == "__main__":
    raise SystemExit(GatewayCLI.main())

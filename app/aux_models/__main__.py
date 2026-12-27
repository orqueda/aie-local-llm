"""Command line for the hosted model containers.

uv run python -m app.aux_models up <embed|rerank|parse|chat|all> [--profile NAME]
uv run python -m app.aux_models status | wait | down | profiles
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from app.aux_models.config import AuxConfig, Server, load_config, resolve
from app.aux_models.launcher import Launcher, LauncherError
from app.core.config import REPO_ROOT


def build_parser(services: Sequence[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.aux_models", description="Start and stop the hosted models."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    target = [*services, "all"]

    up = sub.add_parser(
        "up",
        help="start a service and wait until it answers",
        description="'all' leaves out services that run alone.",
    )
    up.add_argument("service", choices=target)
    up.add_argument("--profile", help="a profile from config/aux-models.yaml")
    up.add_argument("--port", type=int, help="another port, to run two profiles side by side")
    up.add_argument("--text-only", action="store_true", help="no image input (embed, rerank)")
    up.add_argument("--no-wait", action="store_true", help="return once the container starts")
    up.add_argument("--timeout", type=float, default=600, help="seconds to wait for readiness")
    up.add_argument("--dry-run", action="store_true", help="print the docker command only")

    down = sub.add_parser("down", help="stop containers that this tool started")
    down.add_argument("service", choices=target)
    down.add_argument("--profile", help="stop only this profile's container")

    wait = sub.add_parser("wait", help="wait until started services answer")
    wait.add_argument("service", choices=target)
    wait.add_argument("--timeout", type=float, default=600)

    sub.add_parser("status", help="show running containers, their models and GPU memory")
    sub.add_parser("profiles", help="list the configured profiles")
    return parser


def _servers(config: AuxConfig, args: argparse.Namespace) -> list[Server]:
    servers = _resolve(config, args)
    for server in servers:
        for name in server.ignored:
            print(f"{name} is ignored: --profile {server.profile} was given", file=sys.stderr)
    return servers


def _resolve(config: AuxConfig, args: argparse.Namespace) -> list[Server]:
    if args.service != "all":
        return [
            resolve(
                config,
                args.service,
                args.profile,
                port=args.port,
                text_only=args.text_only,
                env=os.environ,
            )
        ]
    if args.port:
        raise ValueError("--port needs a single service")
    shared = {name: spec for name, spec in config.services.items() if not spec.exclusive}
    if args.profile and not any(args.profile in s.profiles for s in shared.values()):
        raise ValueError(f"no service that 'all' starts has a profile {args.profile!r}")
    servers = []
    for name, spec in shared.items():
        profile = args.profile if args.profile in spec.profiles else None
        if args.profile and not profile:
            print(f"{name} has no profile {args.profile!r}; using {spec.profile!r}")
        text_only = args.text_only and spec.text_only_flags is not None
        servers.append(resolve(config, name, profile, text_only=text_only, env=os.environ))
    return servers


def run(args: argparse.Namespace, config: AuxConfig, launcher: Launcher) -> None:
    if args.command == "profiles":
        for name, spec in config.services.items():
            for profile, settings in spec.profiles.items():
                default = " (default)" if profile == spec.profile else ""
                print(f"{name:7} {profile:13} {settings.description}{default}")
    elif args.command == "status":
        print("\n".join(launcher.status()))
    elif args.command == "up":
        for server in _servers(config, args):
            if args.dry_run:
                print(shlex.join(["docker", *launcher.command(server)]))
                continue
            launcher.up(server)
            if not args.no_wait:
                launcher.wait(server.container, server.port, args.timeout)
    else:
        service = None if args.service == "all" else args.service
        if args.command == "down":
            if not launcher.down(service, args.profile):
                print("Nothing to stop.")
            return
        running = launcher.containers(service)
        if not running:
            raise LauncherError("nothing to wait for; start it with up")
        for container in running:
            port = int(container.ports.split("->")[0].rsplit(":", 1)[1])
            launcher.wait(container.name, port, args.timeout)


def main(argv: list[str] | None = None, launcher: Launcher | None = None) -> int:
    config = load_config()
    args = build_parser(list(config.services)).parse_args(argv)
    cache_dir = os.environ.get("NEMOTRON_CACHE_DIR") or config.cache_dir
    try:
        run(args, config, launcher or Launcher(cache_dir))
    except (LauncherError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Variables already in the environment win over .env.
    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("HF_TOKEN"):
        print(
            "Warning: HF_TOKEN is not set; Hugging Face downloads are unauthenticated and slower.",
            file=sys.stderr,
        )
    raise SystemExit(main())
